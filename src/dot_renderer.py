"""
Deterministic DOT / Graphviz Diagram-to-PNG Renderer & LLM DOT Editor (`src/dot_renderer.py`).

Powers Studio's `Recreate` button for `diagram` / DOT blocks so recreating a flowchart,
decision tree, or curve plot renders an exact, legible, zero-hallucination diagram PNG
instead of sending DOT text to a diffusion image generator!

Rendering priority:
  1. Native Graphviz `dot` CLI (`shutil.which("dot")`) when installed (for general DAGs/flowcharts).
  2. Built-in 2x supersampled pure-Python Pillow (`PIL`) + NetworkX renderer (zero extra installs):
     - Automatically detects numeric `[y=...]` curve plots (e.g. DMG p-11 probability curve)
       and renders a publication-grade XY distribution chart with axes, gridlines, shading, and peak callout.
     - Renders general `digraph` / `graph` flowcharts (`rankdir=LR|TB`) with clean layered nodes,
       rounded boxes, crisp arrowheads, and edge labels.
  - Supports visual themes: `parchment` (vintage RPG manual), `blueprint` (dark slate/cyan), `classic_bw` (print B&W).
"""

from __future__ import annotations

import io
import math
import re
import shutil
import subprocess
from typing import Any, Optional

import networkx as nx
from PIL import Image, ImageDraw, ImageFont

_DOT_FENCE_RE = re.compile(r"```(?:dot|graphviz)\s*\n([\s\S]*?)```", re.I)
_RAW_DOT_RE = re.compile(r"\b(?:strict\s+)?(?:di)?graph\b[^{]*\{[\s\S]*\}", re.I)

_THEMES: dict[str, dict[str, Any]] = {
    "parchment": {
        "bg": (248, 241, 224),
        "panel": (253, 249, 238),
        "border": (110, 82, 48),
        "axis": (68, 49, 28),
        "grid": (222, 208, 180),
        "line": (148, 42, 32),
        "fill": (196, 86, 62, 62),
        "accent": (180, 120, 20),
        "node_bg": (255, 250, 236),
        "node_border": (115, 76, 38),
        "text": (38, 26, 16),
        "muted": (106, 86, 62),
    },
    "blueprint": {
        "bg": (11, 17, 32),
        "panel": (15, 23, 42),
        "border": (56, 189, 248),
        "axis": (148, 163, 184),
        "grid": (30, 41, 59),
        "line": (56, 189, 248),
        "fill": (56, 189, 248, 70),
        "accent": (251, 191, 36),
        "node_bg": (30, 41, 59),
        "node_border": (56, 189, 248),
        "text": (226, 232, 240),
        "muted": (148, 163, 184),
    },
    "classic_bw": {
        "bg": (255, 255, 255),
        "panel": (255, 255, 255),
        "border": (25, 25, 25),
        "axis": (20, 20, 20),
        "grid": (215, 215, 215),
        "line": (20, 20, 20),
        "fill": (40, 40, 40, 40),
        "accent": (20, 20, 20),
        "node_bg": (248, 248, 248),
        "node_border": (25, 25, 25),
        "text": (15, 15, 15),
        "muted": (90, 90, 90),
    },
}


def extract_block_dot_source(blk: Optional[dict[str, Any]]) -> str:
    """Extracts Graphviz DOT source from a decoded block (fenced `dot` block or `structured_visual`)."""
    if not blk:
        return ""
    sv = blk.get("structured_visual")
    if isinstance(sv, dict):
        ds = str(sv.get("dot_source") or sv.get("dot") or "").strip()
        if ds:
            return ds
    content = str(blk.get("content") or "")
    m = _DOT_FENCE_RE.search(content)
    if m:
        return m.group(1).strip()
    m2 = _RAW_DOT_RE.search(content)
    if m2:
        return m2.group(0).strip()
    return ""


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/georgiab.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeui.ttf"]
        if bold
        else ["C:/Windows/Fonts/georgia.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"]
    )
    for fp in candidates:
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            pass
    return ImageFont.load_default()


def parse_dot_structure(dot_src: str) -> dict[str, Any]:
    """Parses nodes, labels, edges, rankdir, title, and optional numeric `[y=...]` curve points."""
    clean = re.sub(r"//[^\n]*", "", dot_src or "")
    clean = re.sub(r"/\*[\s\S]*?\*/", "", clean)

    m_rd = re.search(r'\brankdir\s*=\s*"?(LR|RL|TB|BT)"?', clean, re.I)
    rankdir = m_rd.group(1).upper() if m_rd else "TB"

    curve_points: list[tuple[float, float]] = []
    for m in re.finditer(r"\b(-?\d+(?:\.\d+)?)\s*\[\s*[^\]]*?\by\s*=\s*(-?\d+(?:\.\d+)?)[^\]]*\]", clean):
        curve_points.append((float(m.group(1)), float(m.group(2))))

    x_axis_lbl = "Value"
    y_axis_lbl = "Probability / Y"
    m_xl = re.search(r'label\s*=\s*"([^"]*X-axis[^"]*)"', clean, re.I)
    m_yl = re.search(r'label\s*=\s*"([^"]*Y-axis[^"]*)"', clean, re.I)
    if m_xl:
        x_axis_lbl = m_xl.group(1)
    if m_yl:
        y_axis_lbl = m_yl.group(1)

    skip = {"graph", "node", "edge", "digraph", "subgraph", "strict"}
    nodes: dict[str, str] = {}
    edges: list[tuple[str, str, str]] = []

    for m in re.finditer(r'([A-Za-z0-9_"]+)(?:\s*(?:->|--)\s*([A-Za-z0-9_"]+))+(?:\s*\[([^\]]*)\])?', clean):
        full = m.group(0)
        attr = m.group(3) or ""
        m_el = re.search(r'label\s*=\s*"([^"]*)"', attr, re.I)
        e_lbl = m_el.group(1) if m_el else ""
        chain = re.sub(r"\[[\s\S]*\]$", "", full)
        parts = [p.strip().strip('"') for p in re.split(r"->|--", chain) if p.strip()]
        for i, nid in enumerate(parts):
            if nid.lower() not in skip and nid not in nodes:
                nodes[nid] = nid
            if i + 1 < len(parts):
                edges.append((parts[i], parts[i + 1], e_lbl if i == len(parts) - 2 else ""))

    for m in re.finditer(r'(?:^|[;\n{])\s*("[^"]+"|[A-Za-z0-9_]+)\s*\[([^\]]+)\]', clean):
        nid = m.group(1).strip('"')
        if nid.lower() in skip:
            continue
        attrs = m.group(2)
        m_lbl = re.search(r'label\s*=\s*"([^"]*)"', attrs, re.I) or re.search(r"label\s*=\s*([^,\]]+)", attrs, re.I)
        if m_lbl:
            nodes[nid] = m_lbl.group(1).strip().replace("\\n", "\n")
        elif nid not in nodes:
            nodes[nid] = nid

    return {
        "rankdir": rankdir,
        "curve_points": sorted(curve_points, key=lambda p: p[0]),
        "x_axis_label": x_axis_lbl,
        "y_axis_label": y_axis_lbl,
        "nodes": nodes,
        "edges": edges,
    }


def _render_curve_png(parsed: dict[str, Any], width: int, height: int, theme: dict[str, Any], title: str = "") -> bytes:
    scale = 2
    W, H = width * scale, height * scale
    img = Image.new("RGBA", (W, H), theme["bg"] + (255,))
    draw = ImageDraw.Draw(img, "RGBA")

    f_title = _load_font(20 * scale, bold=True)
    f_axis = _load_font(13 * scale, bold=True)
    f_tick = _load_font(11 * scale, bold=False)

    pad_l, pad_r, pad_t, pad_b = 90 * scale, 40 * scale, (56 if title else 34) * scale, 68 * scale
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    # Subtle outer frame
    draw.rounded_rectangle([12 * scale, 12 * scale, W - 12 * scale, H - 12 * scale], radius=10 * scale, fill=theme["panel"] + (255,), outline=theme["border"] + (255,), width=2 * scale)
    if title:
        draw.text((W // 2, 28 * scale), title[:64], fill=theme["text"], font=f_title, anchor="mm")

    pts = parsed["curve_points"]
    min_x, max_x = pts[0][0], pts[-1][0]
    min_y = min(0.0, min(y for _, y in pts))
    max_y = max(1.0, max(y for _, y in pts)) * 1.15

    def sx(x: float) -> float:
        return pad_l + ((x - min_x) / max(1e-6, max_x - min_x)) * pw

    def sy(y: float) -> float:
        return pad_t + ph - ((y - min_y) / max(1e-6, max_y - min_y)) * ph

    # Horizontal gridlines & Y ticks
    for i in range(5):
        yv = min_y + (max_y - min_y) * (i / 4.0)
        yy = sy(yv)
        draw.line([(pad_l, yy), (W - pad_r, yy)], fill=theme["grid"], width=scale)
        draw.text((pad_l - 10 * scale, yy), f"{yv:.1f}", fill=theme["muted"], font=f_tick, anchor="rm")

    # Shaded area under curve
    coords = [(sx(x), sy(y)) for x, y in pts]
    poly = [(sx(min_x), sy(min_y))] + coords + [(sx(max_x), sy(min_y))]
    draw.polygon(poly, fill=theme["fill"])

    # Axes
    draw.line([(pad_l, pad_t), (pad_l, pad_t + ph)], fill=theme["axis"], width=2 * scale)
    draw.line([(pad_l, pad_t + ph), (W - pad_r, pad_t + ph)], fill=theme["axis"], width=2 * scale)

    # Smooth-ish polyline + dots
    draw.line(coords, fill=theme["line"], width=3 * scale, joint="curve")
    r_dot = 4 * scale
    for (x, y), (px, py) in zip(pts, coords):
        draw.ellipse([px - r_dot, py - r_dot, px + r_dot, py + r_dot], fill=theme["line"], outline=theme["panel"], width=scale)

    # X ticks
    step = max(1, len(pts) // 10)
    for idx, (x, _) in enumerate(pts):
        if idx % step == 0 or idx == len(pts) - 1:
            xx = sx(x)
            draw.line([(xx, pad_t + ph), (xx, pad_t + ph + 5 * scale)], fill=theme["axis"], width=scale)
            lbl = str(int(x)) if x == int(x) else f"{x:.1f}"
            draw.text((xx, pad_t + ph + 16 * scale), lbl, fill=theme["muted"], font=f_tick, anchor="mm")

    # Peak annotation
    peak_x, peak_y = max(pts, key=lambda p: p[1])
    ppx, ppy = sx(peak_x), sy(peak_y)
    pr = 6 * scale
    draw.ellipse([ppx - pr, ppy - pr, ppx + pr, ppy + pr], fill=theme["accent"], outline=theme["axis"], width=scale)
    pk_lbl = f"Peak: X={int(peak_x) if peak_x == int(peak_x) else peak_x}, Y={peak_y:.1f}%"
    draw.text((ppx, max(pad_t + 10 * scale, ppy - 18 * scale)), pk_lbl, fill=theme["text"], font=f_axis, anchor="mm")

    # Axis titles
    draw.text((pad_l + pw // 2, H - 24 * scale), parsed["x_axis_label"], fill=theme["text"], font=f_axis, anchor="mm")
    draw.text((pad_l + 6 * scale, pad_t - 12 * scale), parsed["y_axis_label"], fill=theme["text"], font=f_axis, anchor="lm")

    final = img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    final.save(buf, format="PNG")
    return buf.getvalue()


def _render_dag_png(parsed: dict[str, Any], width: int, height: int, theme: dict[str, Any], title: str = "") -> bytes:
    scale = 2
    W, H = width * scale, height * scale
    img = Image.new("RGBA", (W, H), theme["bg"] + (255,))
    draw = ImageDraw.Draw(img, "RGBA")

    f_title = _load_font(18 * scale, bold=True)
    f_node = _load_font(12 * scale, bold=True)
    f_edge = _load_font(10 * scale, bold=False)

    draw.rounded_rectangle([10 * scale, 10 * scale, W - 10 * scale, H - 10 * scale], radius=10 * scale, fill=theme["panel"] + (255,), outline=theme["border"] + (255,), width=2 * scale)
    top_pad = 50 * scale if title else 28 * scale
    if title:
        draw.text((W // 2, 26 * scale), title[:64], fill=theme["text"], font=f_title, anchor="mm")

    nodes = list(parsed["nodes"].items())
    edges = parsed["edges"]
    if not nodes:
        draw.text((W // 2, H // 2), "Empty DOT Diagram", fill=theme["muted"], font=f_title, anchor="mm")
        final = img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        final.save(buf, format="PNG")
        return buf.getvalue()

    G = nx.DiGraph()
    for nid, lbl in nodes:
        G.add_node(nid, label=lbl)
    for u, v, el in edges:
        G.add_edge(u, v, label=el)

    # Topological layering (cycle-safe BFS)
    layers: dict[str, int] = {}
    roots = [n for n in G.nodes() if G.in_degree(n) == 0] or [nodes[0][0]]
    q = list(roots)
    for r in roots:
        layers[r] = 0
    idx = 0
    while idx < len(q):
        u = q[idx]
        idx += 1
        lu = layers[u]
        for v in G.successors(u):
            if v not in layers or (layers[v] < lu + 1 and lu < 10):
                layers[v] = lu + 1
                q.append(v)
    for n in G.nodes():
        layers.setdefault(n, 0)

    by_lv: dict[int, list[str]] = {}
    for n, lv in layers.items():
        by_lv.setdefault(lv, []).append(n)
    sorted_lvs = sorted(by_lv.keys())
    n_lvs = max(1, len(sorted_lvs))
    max_per_lv = max(len(v) for v in by_lv.values())

    is_lr = parsed["rankdir"] in ("LR", "RL")
    usable_w = W - 80 * scale
    usable_h = H - top_pad - 40 * scale

    box_w = min(150 * scale, max(76 * scale, int((usable_w / max(1, n_lvs if is_lr else max_per_lv)) * 0.72)))
    box_h = min(46 * scale, max(28 * scale, int((usable_h / max(1, max_per_lv if is_lr else n_lvs)) * 0.56)))

    pos: dict[str, tuple[float, float]] = {}
    for li, lv in enumerate(sorted_lvs):
        row = by_lv[lv]
        for ri, nid in enumerate(row):
            if is_lr:
                cx = 40 * scale + (usable_w / n_lvs) * (li + 0.5)
                cy = top_pad + (usable_h / max(1, len(row))) * (ri + 0.5)
            else:
                cx = 40 * scale + (usable_w / max(1, len(row))) * (ri + 0.5)
                cy = top_pad + (usable_h / n_lvs) * (li + 0.5)
            pos[nid] = (cx, cy)

    # Draw edges with arrowheads
    for u, v, el in edges:
        if u not in pos or v not in pos or u == v:
            continue
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy) or 1.0
        ux, uy = dx / dist, dy / dist
        # Trim line to stop at target box boundary
        trim = min(dist * 0.45, (box_w * 0.52 if abs(ux) > abs(uy) else box_h * 0.54))
        ex, ey = x2 - ux * trim, y2 - uy * trim
        sx_, sy_ = x1 + ux * trim * 0.85, y1 + uy * trim * 0.85
        draw.line([(sx_, sy_), (ex, ey)], fill=theme["axis"], width=2 * scale)
        # Arrowhead
        ah = 9 * scale
        px, py = -uy, ux
        tip = (ex, ey)
        left = (ex - ux * ah + px * ah * 0.48, ey - uy * ah + py * ah * 0.48)
        right = (ex - ux * ah - px * ah * 0.48, ey - uy * ah - py * ah * 0.48)
        draw.polygon([tip, left, right], fill=theme["axis"])
        if el:
            draw.text(((sx_ + ex) / 2, (sy_ + ey) / 2 - 8 * scale), el[:24], fill=theme["muted"], font=f_edge, anchor="mm")

    # Draw nodes
    for nid, lbl in nodes:
        cx, cy = pos[nid]
        x0, y0, x1, y1 = cx - box_w / 2, cy - box_h / 2, cx + box_w / 2, cy + box_h / 2
        draw.rounded_rectangle([x0, y0, x1, y1], radius=8 * scale, fill=theme["node_bg"] + (255,), outline=theme["node_border"] + (255,), width=2 * scale)
        short = lbl.replace("\n", " ")[:24]
        draw.text((cx, cy), short, fill=theme["text"], font=f_node, anchor="mm")

    final = img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    final.save(buf, format="PNG")
    return buf.getvalue()


def render_dot_to_png_bytes(
    dot_src: str,
    *,
    width: int = 768,
    height: int = 540,
    theme: str = "parchment",
    title: str = "",
) -> tuple[bytes, dict[str, Any]]:
    """
    Renders a Graphviz DOT string to crisp PNG bytes.
    Returns `(png_bytes, meta)` matching the exact `(bytes, dict)` contract of `generate_recreation_image()`.
    """
    src = (dot_src or "").strip()
    if not src:
        raise ValueError("Empty DOT source.")
    theme_key = (theme or "parchment").strip().lower()
    if theme_key not in _THEMES:
        theme_key = "parchment"
    th = _THEMES[theme_key]

    parsed = parse_dot_structure(src)
    is_curve = len(parsed["curve_points"]) >= 4

    # 1. Curve plots always use our dedicated high-DPI XY curve plotter (Graphviz `dot` ignores `y=`!)
    if is_curve:
        png = _render_curve_png(parsed, width=width, height=height, theme=th, title=title)
        return png, {
            "backend": "dot",
            "engine": "pil_curve_plotter",
            "model": f"dot:{theme_key}",
            "theme": theme_key,
            "width": width,
            "height": height,
            "points": len(parsed["curve_points"]),
        }

    # 2. If native Graphviz `dot` CLI is installed, use it for complex general flowcharts!
    dot_bin = shutil.which("dot")
    if dot_bin:
        try:
            proc = subprocess.run(
                [dot_bin, "-Tpng", f"-Gdpi=150"],
                input=src.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=15,
                check=True,
            )
            if proc.stdout:
                return proc.stdout, {
                    "backend": "dot",
                    "engine": "graphviz_cli",
                    "model": f"dot:{theme_key}",
                    "theme": theme_key,
                }
        except Exception:
            pass

    # 3. Built-in 2x supersampled NetworkX + Pillow DAG renderer (zero external deps!)
    png = _render_dag_png(parsed, width=width, height=height, theme=th, title=title)
    return png, {
        "backend": "dot",
        "engine": "pil_dag_renderer",
        "model": f"dot:{theme_key}",
        "theme": theme_key,
        "width": width,
        "height": height,
        "nodes": len(parsed["nodes"]),
        "edges": len(parsed["edges"]),
    }


def modify_dot_source(
    dot_src: str,
    modification: str,
    llm_client: Any,
    model: str = "gemma4:latest",
) -> str:
    """Uses the LLM to apply a user's edit instruction directly to Graphviz DOT source."""
    prompt = (
        "You are a precise Graphviz DOT diagram editor. Apply the user's modification to the DOT graph below.\n"
        "Return ONLY the updated valid Graphviz DOT code (`digraph ... { ... }`) with NO markdown fences or commentary.\n\n"
        f"CURRENT DOT:\n{dot_src}\n\n"
        f"MODIFICATION:\n{modification}"
    )
    out = llm_client.chat(model, prompt, temperature=0.1, num_ctx=4096, num_predict=1024, think=False).strip()
    m = _DOT_FENCE_RE.search(out)
    if m:
        return m.group(1).strip()
    m2 = _RAW_DOT_RE.search(out)
    return m2.group(0).strip() if m2 else out
