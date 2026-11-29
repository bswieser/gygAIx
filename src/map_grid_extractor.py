"""
Deterministic OpenCV Graph-Paper Grid Extractor & Pure-Spec SVG Map Renderer.

Given a cropped RPG dungeon/tactical map image:
  1. Detects whether a regular periodic graph-paper grid is present using 1D
     autocorrelation of horizontal & vertical thin-gridline projections (~25ms CPU).
  2. Extracts exact cell pitch `(dx, dy)`, origin `(x0, y0)`, and trimmed active
     dimensions `(cols, rows)`.
  3. Classifies every cell `(col, row)` into open floor (`1`) vs. solid rock (`0`)
     with high noise immunity to room numbers, stairs hatching, and symbols.
  4. Losslessly compresses the binary occupancy grid into minimal sparse floor
     rectangles `floor_rects: [[x, y, w, h], ...]` (~1-3 KB JSON).
  5. Renders a coordinate-ruled overlay image (column/row rulers stamped along
     all 4 borders) so the VLM can anchor room IDs, doors, secret doors, stairs,
     and transitions to exact `(col, row)` cells without counting drift.
  6. Computes exact BFS corridor distances (in cells & feet) across the measured
     floor grid between anchored rooms and renders a pure-JSON SVG redraw for
     side-by-side "Test Redraw" verification against the original scan.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _autocorr_pitch(profile: np.ndarray, min_p: int, max_p: int) -> tuple[Optional[float], float]:
    """Finds the fundamental periodic grid pitch in a 1D line-energy signal via autocorrelation."""
    n = len(profile)
    if n < min_p * 3:
        return None, 0.0
    sig = profile.astype(np.float64)
    sig = sig - np.mean(sig)
    denom = float(np.dot(sig, sig))
    if denom < 1e-6:
        return None, 0.0

    hi = min(max_p, n // 3)
    if hi <= min_p:
        return None, 0.0

    scores = np.zeros(hi + 1, dtype=np.float64)
    for lag in range(min_p, hi + 1):
        scores[lag] = float(np.dot(sig[:-lag], sig[lag:])) / denom

    # Prefer fundamental pitch: score(p) + 0.5 * score(2p) so we don't lock onto a 2x harmonic
    combined = np.full(hi + 1, -1.0, dtype=np.float64)
    for lag in range(min_p, hi + 1):
        s1 = scores[lag]
        s2 = scores[2 * lag] if 2 * lag <= hi else 0.0
        # Penalize if lag/2 is already a strong peak (meaning `lag` is actually a 2x multiple!)
        half = lag // 2
        if half >= min_p and scores[half] > 0.65 * s1 and scores[half] > 0.18:
            s1 *= 0.45
        combined[lag] = s1 + 0.45 * max(0.0, s2)

    best_lag = int(np.argmax(combined))
    best_raw = float(scores[best_lag])
    if best_raw < 0.16:
        return None, best_raw

    # Sub-pixel parabolic refinement around best_lag
    if min_p < best_lag < hi:
        y0, y1, y2 = scores[best_lag - 1], scores[best_lag], scores[best_lag + 1]
        d = (y0 - 2.0 * y1 + y2)
        if abs(d) > 1e-9:
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / d))
            return float(best_lag) + delta, best_raw
    return float(best_lag), best_raw


def _refine_pitch_and_phase(profile: np.ndarray, rough_pitch: float) -> tuple[float, float, float]:
    """Refines floating-point grid pitch and phase (x0 in [0, pitch)) maximizing comb-filter line hits."""
    n = len(profile)
    # Smooth slightly (3px kernel) so 1-2px lines align cleanly across the full span
    ker = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    smooth = np.convolve(profile.astype(np.float64), ker, mode="same")

    best_score = -1.0
    best_p = rough_pitch
    best_phase = 0.0

    # Fine pitch sweep +-3% around rough_pitch
    p_lo = max(10.0, rough_pitch * 0.965)
    p_hi = rough_pitch * 1.035
    for p in np.linspace(p_lo, p_hi, 35):
        n_steps = max(12, int(round(p)))
        phases = np.linspace(0.0, p, n_steps, endpoint=False)
        for ph in phases:
            idxs = np.round(np.arange(ph, n, p)).astype(np.int32)
            idxs = idxs[(idxs >= 0) & (idxs < n)]
            if len(idxs) < 4:
                continue
            sc = float(np.mean(smooth[idxs]))
            if sc > best_score:
                best_score = sc
                best_p = float(p)
                best_phase = float(ph)

    mean_bg = float(np.mean(smooth)) + 1e-6
    contrast = best_score / mean_bg
    return best_p, best_phase, contrast


def compress_grid_to_rects(occ: np.ndarray) -> list[list[int]]:
    """
    Losslessly compresses a 2D binary occupancy matrix (`rows x cols`, 1=floor, 0=rock)
    into compact sparse rectangles `[x, y, w, h]` via horizontal run merging + vertical stacking.
    """
    rows, cols = occ.shape
    # Step 1: Extract maximal horizontal runs per row -> dict[(x, w)] = list of y
    runs_by_span: dict[tuple[int, int], list[int]] = {}
    for y in range(rows):
        x = 0
        while x < cols:
            if occ[y, x]:
                x0 = x
                while x < cols and occ[y, x]:
                    x += 1
                runs_by_span.setdefault((x0, x - x0), []).append(y)
            else:
                x += 1

    # Step 2: Merge contiguous vertical rows sharing the exact same (x, w) span
    rects: list[list[int]] = []
    for (x0, w), ys in runs_by_span.items():
        ys.sort()
        y_start = ys[0]
        y_prev = ys[0]
        for y in ys[1:]:
            if y == y_prev + 1:
                y_prev = y
            else:
                rects.append([int(x0), int(y_start), int(w), int(y_prev - y_start + 1)])
                y_start = y
                y_prev = y
        rects.append([int(x0), int(y_start), int(w), int(y_prev - y_start + 1)])

    rects.sort(key=lambda r: (r[1], r[0]))
    return rects


def decompress_rects_to_grid(cols: int, rows: int, floor_rects: list[list[int]]) -> np.ndarray:
    """Reconstructs exact `rows x cols` binary occupancy matrix purely from sparse `floor_rects`."""
    occ = np.zeros((max(1, int(rows)), max(1, int(cols))), dtype=np.uint8)
    for rect in floor_rects or []:
        if len(rect) < 4:
            continue
        x, y, w, h = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(cols, x + max(0, w))
        y2 = min(rows, y + max(0, h))
        if x2 > x1 and y2 > y1:
            occ[y1:y2, x1:x2] = 1
    return occ


def extract_graph_paper_grid(pil_img: Image.Image) -> dict[str, Any]:
    """
    Detects a graph-paper grid in a cropped map image and extracts its exact sparse
    floor occupancy (`floor_rects`), dimensions (`cols`, `rows`), cell pixel pitch,
    and active pixel bounding box.

    Returns `{"grid_detected": False, ...}` cleanly for non-grid / overland maps.
    """
    rgb = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    if min(h, w) < 120:
        return {"grid_detected": False, "reason": "crop_too_small"}

    # Detect polarity: dark-rock/white-floor (classic DMG/TSR) vs. light-background/drawn-walls
    dark_frac = float(np.mean(gray < 120))
    bright_frac = float(np.mean(gray > 185))
    is_dark_rock = dark_frac > 0.35 and bright_frac > 0.08

    # Build 1D vertical & horizontal gridline projection signals
    if is_dark_rock:
        # Thin dark gridlines strictly sandwiched between bright white floor pixels!
        # Completely immune to solid black rock walls and interior text blobs.
        bright = gray > 175
        dark_line = gray < 165
        v_mask = np.zeros_like(dark_line)
        h_mask = np.zeros_like(dark_line)
        # Check spacing of 2..4px on either side to catch 1-3px gridlines cleanly
        for d in (2, 3):
            v_mask[:, d:-d] |= dark_line[:, d:-d] & bright[:, :-2 * d] & bright[:, 2 * d:]
            h_mask[d:-d, :] |= dark_line[d:-d, :] & bright[:-2 * d, :] & bright[2 * d:, :]
        vx = v_mask.sum(axis=0).astype(np.float64)
        vy = h_mask.sum(axis=1).astype(np.float64)
    else:
        # Light-paper grid: use morphological black-hat (thin lines darker than local 9px neighborhood)
        k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
        k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9))
        bh_v = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_v)
        bh_h = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_h)
        vx = (bh_v > 18).sum(axis=0).astype(np.float64)
        vy = (bh_h > 18).sum(axis=1).astype(np.float64)

    min_p = max(10, int(min(h, w) * 0.012))
    max_p = max(min_p + 10, int(min(h, w) * 0.14))

    px_rough, sx = _autocorr_pitch(vx, min_p, max_p)
    py_rough, sy = _autocorr_pitch(vy, min_p, max_p)

    if px_rough is None or py_rough is None:
        return {"grid_detected": False, "reason": f"no_periodic_grid (sx={sx:.2f}, sy={sy:.2f})"}

    # Graph paper squares must be approximately square (within 18% aspect tolerance)
    aspect = max(px_rough, py_rough) / max(1.0, min(px_rough, py_rough))
    if aspect > 1.22:
        return {"grid_detected": False, "reason": f"non_square_pitch (px={px_rough:.1f}, py={py_rough:.1f})"}

    dx, x0, cx = _refine_pitch_and_phase(vx, px_rough)
    dy, y0, cy = _refine_pitch_and_phase(vy, py_rough)

    if cx < 1.55 or cy < 1.55:
        return {"grid_detected": False, "reason": f"weak_grid_contrast (cx={cx:.2f}, cy={cy:.2f})"}

    # Build full grid cell coordinates
    raw_cols = int(np.floor((w - x0) / dx))
    raw_rows = int(np.floor((h - y0) / dy))
    if raw_cols < 4 or raw_rows < 4 or raw_cols > 120 or raw_rows > 120:
        return {"grid_detected": False, "reason": f"unreasonable_grid_size ({raw_cols}x{raw_rows})"}

    # Classify each cell `(c, r)` as open floor (1) vs. solid rock/exterior (0)
    occ_full = np.zeros((raw_rows, raw_cols), dtype=np.uint8)
    mx = max(2, int(round(dx * 0.18)))
    my = max(2, int(round(dy * 0.18)))

    if is_dark_rock:
        floor_mask = gray > 165
        for r in range(raw_rows):
            ya = int(round(y0 + r * dy)) + my
            yb = int(round(y0 + (r + 1) * dy)) - my
            if yb <= ya:
                continue
            for c in range(raw_cols):
                xa = int(round(x0 + c * dx)) + mx
                xb = int(round(x0 + (c + 1) * dx)) - mx
                if xb <= xa:
                    continue
                patch = floor_mask[ya:yb, xa:xb]
                if patch.size > 0 and float(np.mean(patch)) >= 0.28:
                    occ_full[r, c] = 1
    else:
        # For light-paper maps, walls/cross-hatching are dark; open rooms are bright interior cells
        # connected inside the drawn wall perimeter. Sample brightness >= 0.72 & low edge density.
        bright_mask = gray > 195
        for r in range(raw_rows):
            ya = int(round(y0 + r * dy)) + my
            yb = int(round(y0 + (r + 1) * dy)) - my
            if yb <= ya:
                continue
            for c in range(raw_cols):
                xa = int(round(x0 + c * dx)) + mx
                xb = int(round(x0 + (c + 1) * dx)) - mx
                if xb <= xa:
                    continue
                patch = bright_mask[ya:yb, xa:xb]
                if patch.size > 0 and float(np.mean(patch)) >= 0.65:
                    occ_full[r, c] = 1

    # Trim outer all-rock border rows/cols so (0, 0) is the active dungeon top-left!
    ys_nz, xs_nz = np.where(occ_full > 0)
    if len(xs_nz) < 6:
        return {"grid_detected": False, "reason": "too_few_open_cells"}

    c_min, c_max = int(xs_nz.min()), int(xs_nz.max())
    r_min, r_max = int(ys_nz.min()), int(ys_nz.max())
    occ = occ_full[r_min : r_max + 1, c_min : c_max + 1]
    rows, cols = occ.shape

    origin_px_x = float(x0 + c_min * dx)
    origin_px_y = float(y0 + r_min * dy)

    floor_rects = compress_grid_to_rects(occ)
    open_cells = int(occ.sum())

    # Extract connected open components (helps verify map connectivity)
    n_cc, _labels, stats, _centroids = cv2.connectedComponentsWithStats(occ, connectivity=4)
    components = []
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area >= 2:
            components.append(
                {
                    "bbox_cells": [
                        int(stats[cid, cv2.CC_STAT_LEFT]),
                        int(stats[cid, cv2.CC_STAT_TOP]),
                        int(stats[cid, cv2.CC_STAT_WIDTH]),
                        int(stats[cid, cv2.CC_STAT_HEIGHT]),
                    ],
                    "area_sq": area,
                }
            )

    return {
        "grid_detected": True,
        "polarity": "dark_rock_white_floor" if is_dark_rock else "light_grid",
        "cols": int(cols),
        "rows": int(rows),
        "cell_px": [round(dx, 2), round(dy, 2)],
        "origin_px": [round(origin_px_x, 2), round(origin_px_y, 2)],
        "confidence": round(min(1.0, (cx + cy) / 8.0), 3),
        "open_cells": open_cells,
        "total_cells": int(cols * rows),
        "floor_rects": floor_rects,
        "connected_components": len(components),
    }


def render_ruled_map_overlay(pil_img: Image.Image, grid_info: dict[str, Any], max_dim: int = 1280) -> Image.Image:
    """
    Renders a crisp coordinate-ruled image of the map with exact column indices (`0..cols-1`)
    and row indices (`0..rows-1`) stamped along all 4 margins plus subtle major ticks every 5 cells.
    Sending this ruled image to the VLM dramatically improves room `(col, row)` anchor accuracy!
    """
    if not grid_info.get("grid_detected"):
        return pil_img

    cols = int(grid_info["cols"])
    rows = int(grid_info["rows"])
    dx, dy = float(grid_info["cell_px"][0]), float(grid_info["cell_px"][1])
    ox, oy = float(grid_info["origin_px"][0]), float(grid_info["origin_px"][1])

    # Crop tightly around the active grid (+1 cell padding) before adding ruler margins
    src_w, src_h = pil_img.size
    pad_x = max(8, int(round(dx * 0.5)))
    pad_y = max(8, int(round(dy * 0.5)))
    crop_x1 = max(0, int(round(ox)) - pad_x)
    crop_y1 = max(0, int(round(oy)) - pad_y)
    crop_x2 = min(src_w, int(round(ox + cols * dx)) + pad_x)
    crop_y2 = min(src_h, int(round(oy + rows * dy)) + pad_y)

    cropped = pil_img.crop((crop_x1, crop_y1, crop_x2, crop_y2)).convert("RGB")
    cw, ch = cropped.size
    rel_ox = ox - crop_x1
    rel_oy = oy - crop_y1

    margin = max(28, int(round(max(dx, dy) * 1.1)))
    canvas = Image.new("RGB", (cw + margin * 2, ch + margin * 2), (18, 24, 38))
    canvas.paste(cropped, (margin, margin))
    draw = ImageDraw.Draw(canvas)

    try:
        font = ImageFont.truetype("arial.ttf", max(11, int(round(min(dx, dy) * 0.42))))
    except Exception:
        font = ImageFont.load_default()

    # Column ticks & numbers along top and bottom margins
    step_c = 1 if dx >= 24 else 2
    for c in range(cols):
        cx = margin + rel_ox + (c + 0.5) * dx
        gx = margin + rel_ox + c * dx
        if c % 5 == 0:
            # Subtle major vertical guide tick on margins & faint corner marks
            draw.line([(gx, margin - 8), (gx, margin)], fill=(56, 189, 248), width=2)
            draw.line([(gx, margin + ch), (gx, margin + ch + 8)], fill=(56, 189, 248), width=2)
        if c % step_c == 0:
            lbl = str(c)
            color = (250, 204, 21) if c % 5 == 0 else (186, 230, 253)
            draw.text((cx - 6, 6), lbl, fill=color, font=font)
            draw.text((cx - 6, margin + ch + 6), lbl, fill=color, font=font)

    # Row ticks & numbers along left and right margins
    step_r = 1 if dy >= 24 else 2
    for r in range(rows):
        cy = margin + rel_oy + (r + 0.5) * dy
        gy = margin + rel_oy + r * dy
        if r % 5 == 0:
            draw.line([(margin - 8, gy), (margin, gy)], fill=(56, 189, 248), width=2)
            draw.line([(margin + cw, gy), (margin + cw + 8, gy)], fill=(56, 189, 248), width=2)
        if r % step_r == 0:
            lbl = str(r)
            color = (250, 204, 21) if r % 5 == 0 else (186, 230, 253)
            draw.text((4, cy - 6), lbl, fill=color, font=font)
            draw.text((margin + cw + 5, cy - 6), lbl, fill=color, font=font)

    if max(canvas.size) > max_dim:
        sc = max_dim / float(max(canvas.size))
        canvas = canvas.resize((max(1, int(canvas.width * sc)), max(1, int(canvas.height * sc))), Image.Resampling.LANCZOS)
    return canvas


def bfs_grid_distance(
    occ: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> Optional[int]:
    """Computes shortest 4-connected corridor distance (in grid squares) across open floor cells."""
    rows, cols = occ.shape
    sx, sy = int(start[0]), int(start[1])
    gx, gy = int(goal[0]), int(goal[1])
    if not (0 <= sx < cols and 0 <= sy < rows and 0 <= gx < cols and 0 <= gy < rows):
        return None

    # Snap start/goal to nearest open cell within radius 2 if slightly off
    def snap(x: int, y: int) -> Optional[tuple[int, int]]:
        if occ[y, x]:
            return (x, y)
        for rad in (1, 2):
            for dy in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < cols and 0 <= ny < rows and occ[ny, nx]:
                        return (nx, ny)
        return None

    s_pt = snap(sx, sy)
    g_pt = snap(gx, gy)
    if not s_pt or not g_pt:
        return None
    if s_pt == g_pt:
        return 0

    q = deque([(s_pt[0], s_pt[1], 0)])
    seen = {s_pt}
    while q:
        cx, cy, dist = q.popleft()
        for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
            if 0 <= nx < cols and 0 <= ny < rows and occ[ny, nx] and (nx, ny) not in seen:
                if (nx, ny) == g_pt:
                    return dist + 1
                seen.add((nx, ny))
                q.append((nx, ny, dist + 1))
    return None


def parse_cell_size_ft(grid_scale: str) -> Optional[int]:
    """Parses e.g. '1 sq = 10 ft' or '1 square = 5 feet' -> 10 or 5."""
    import re

    s = str(grid_scale or "").lower()
    m = re.search(r"=\s*(\d+)\s*(?:ft|feet|foot|')", s)
    if m:
        return int(m.group(1))
    m2 = re.search(r"(\d+)\s*(?:ft|feet|foot|')\s*(?:per|/)\s*(?:sq|square|cell)", s)
    if m2:
        return int(m2.group(1))
    return None


def enrich_map_spec_with_grid(
    map_spec: dict[str, Any],
    grid_info: dict[str, Any],
) -> dict[str, Any]:
    """
    Merges deterministic OpenCV sparse grid geometry (`floor_rects`, `cols`, `rows`)
    with VLM semantic room anchors, portals, and FSM transitions — computing exact
    room dimensions/areas and BFS corridor distances in squares and feet!
    """
    spec = dict(map_spec)
    if not grid_info.get("grid_detected"):
        spec["grid_detected"] = False
        return spec

    cols = int(grid_info["cols"])
    rows = int(grid_info["rows"])
    cell_ft = parse_cell_size_ft(spec.get("grid_scale", "")) or 10
    occ = decompress_rects_to_grid(cols, rows, grid_info["floor_rects"])

    spec["grid_detected"] = True
    spec["grid"] = {
        "cols": cols,
        "rows": rows,
        "cell_size_ft": cell_ft,
        "cell_px": grid_info["cell_px"],
        "origin": "top_left",
        "polarity": grid_info.get("polarity", "dark_rock_white_floor"),
        "confidence": grid_info.get("confidence", 0.0),
        "open_cells": grid_info.get("open_cells", int(occ.sum())),
    }
    spec["floor_rects"] = grid_info["floor_rects"]

    # Map room IDs to their anchored center cell for BFS distance calculations
    room_cells: dict[str, tuple[int, int]] = {}
    for st in spec.get("states") or []:
        bbox = st.get("bbox_cells")
        cell = st.get("cell")
        if isinstance(bbox, list) and len(bbox) == 4:
            x, y, w, h = [int(v) for v in bbox]
            x = max(0, min(cols - 1, x))
            y = max(0, min(rows - 1, y))
            w = max(1, min(cols - x, w))
            h = max(1, min(rows - y, h))
            st["bbox_cells"] = [x, y, w, h]
            st["dims_sq"] = f"{w}x{h}"
            st["dims_ft"] = f"{w * cell_ft}x{h * cell_ft} ft"
            # Count actual CV open cells inside this room bbox
            cv_area = int(occ[y : y + h, x : x + w].sum())
            st["area_sq"] = cv_area if cv_area > 0 else (w * h)
            st["area_ft2"] = st["area_sq"] * cell_ft * cell_ft
            cx, cy = x + w // 2, y + h // 2
            st["cell"] = [cx, cy]
            room_cells[str(st["id"])] = (cx, cy)
        elif isinstance(cell, list) and len(cell) == 2:
            cx = max(0, min(cols - 1, int(cell[0])))
            cy = max(0, min(rows - 1, int(cell[1])))
            st["cell"] = [cx, cy]
            room_cells[str(st["id"])] = (cx, cy)
            # Estimate local room bbox if VLM gave a point but not dims
            if not st.get("dims_sq"):
                st["dims_sq"] = "1x1"
                st["dims_ft"] = f"{cell_ft}x{cell_ft} ft"

    # Compute exact grid-path corridor distances for every transition whose endpoints have cells
    for tr in spec.get("transitions") or []:
        s_cell = room_cells.get(str(tr.get("from")))
        g_cell = room_cells.get(str(tr.get("to")))
        if s_cell and g_cell:
            dist_sq = bfs_grid_distance(occ, s_cell, g_cell)
            if dist_sq is not None:
                tr["distance_sq"] = dist_sq
                tr["distance_ft"] = dist_sq * cell_ft

    return spec


def render_map_spec_svg(map_spec: dict[str, Any], *, show_fsm: bool = True, cell_px: int = 18) -> str:
    """
    Pure-Spec SVG Redraw Renderer: draws the entire dungeon map SOLELY from the
    saved JSON `map_spec` (zero access to the original scanned image!) so users
    can visually verify fidelity side-by-side in Studio's "Test Redraw" view.
    """
    grid = map_spec.get("grid") or {}
    cols = int(grid.get("cols") or 0)
    rows = int(grid.get("rows") or 0)
    floor_rects = map_spec.get("floor_rects") or []
    states = map_spec.get("states") or []
    transitions = map_spec.get("transitions") or []
    portals = map_spec.get("portals") or []
    cell_ft = int(grid.get("cell_size_ft") or 10)

    if cols <= 0 or rows <= 0 or not floor_rects:
        # Fallback schematic SVG for non-grid FSM maps
        w_svg, h_svg = 520, 320
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w_svg} {h_svg}" width="100%">'
            f'<rect width="{w_svg}" height="{h_svg}" fill="#0b1120"/>'
            f'<text x="20" y="40" fill="#fbbf24" font-family="Consolas,monospace" font-size="14">'
            f'Non-grid FSM map ({len(states)} states, {len(transitions)} transitions) — re-decode a graph-paper map for spatial redraw.</text></svg>'
        )

    pad = 28
    w_svg = cols * cell_px + pad * 2
    h_svg = rows * cell_px + pad * 2
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w_svg} {h_svg}" width="100%" style="background:#111827;border-radius:6px;">',
        # Solid stone rock background inside map frame
        f'<rect x="{pad}" y="{pad}" width="{cols * cell_px}" height="{rows * cell_px}" fill="#1f2937" stroke="#334155" stroke-width="1.5"/>',
    ]

    # 1. Open floor rectangles reconstructed purely from sparse `floor_rects`
    for rect in floor_rects:
        if len(rect) < 4:
            continue
        x, y, rw, rh = [int(v) for v in rect[:4]]
        parts.append(
            f'<rect x="{pad + x * cell_px}" y="{pad + y * cell_px}" '
            f'width="{rw * cell_px}" height="{rh * cell_px}" fill="#f8fafc"/>'
        )

    # 2. Crisp graph-paper grid lines clipped visually over open floor (drawn subtle dark)
    occ = decompress_rects_to_grid(cols, rows, floor_rects)
    for r in range(rows):
        for c in range(cols):
            if occ[r, c]:
                px = pad + c * cell_px
                py = pad + r * cell_px
                parts.append(
                    f'<rect x="{px}" y="{py}" width="{cell_px}" height="{cell_px}" '
                    f'fill="none" stroke="#94a3b8" stroke-width="0.6"/>'
                )

    # 3. Coordinate rulers along top & left margins (every 5 cells)
    for c in range(0, cols, 5):
        cx = pad + c * cell_px + cell_px * 0.5
        parts.append(
            f'<text x="{cx:.1f}" y="{pad - 8}" text-anchor="middle" fill="#93c5fd" '
            f'font-family="Consolas,monospace" font-size="10">{c}</text>'
        )
    for r in range(0, rows, 5):
        cy = pad + r * cell_px + cell_px * 0.65
        parts.append(
            f'<text x="{pad - 8}" y="{cy:.1f}" text-anchor="end" fill="#93c5fd" '
            f'font-family="Consolas,monospace" font-size="10">{r}</text>'
        )

    # 4. Optional FSM navigation edges overlay
    room_centers: dict[str, tuple[float, float]] = {}
    for st in states:
        cell = st.get("cell")
        if isinstance(cell, list) and len(cell) == 2:
            room_centers[str(st["id"])] = (
                pad + (float(cell[0]) + 0.5) * cell_px,
                pad + (float(cell[1]) + 0.5) * cell_px,
            )

    if show_fsm:
        for tr in transitions:
            p1 = room_centers.get(str(tr.get("from")))
            p2 = room_centers.get(str(tr.get("to")))
            if p1 and p2:
                via = str(tr.get("via") or "passage").lower()
                col = "#f59e0b" if "door" in via else ("#ec4899" if "secret" in via else "#6366f1")
                parts.append(
                    f'<line x1="{p1[0]:.1f}" y1="{p1[1]:.1f}" x2="{p2[0]:.1f}" y2="{p2[1]:.1f}" '
                    f'stroke="{col}" stroke-width="1.6" stroke-dasharray="4 3" opacity="0.75"/>'
                )

    # 5. Portals (doors, secret doors, stairs, traps)
    for pt in portals:
        c_xy = pt.get("cell")
        if not (isinstance(c_xy, list) and len(c_xy) == 2):
            continue
        px = pad + (float(c_xy[0]) + 0.5) * cell_px
        py = pad + (float(c_xy[1]) + 0.5) * cell_px
        ptype = str(pt.get("type") or "door").lower()
        if "secret" in ptype:
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{cell_px*0.32:.1f}" fill="#db2777"/>')
            parts.append(
                f'<text x="{px:.1f}" y="{py+3.5:.1f}" text-anchor="middle" fill="#fff" '
                f'font-family="Consolas,monospace" font-size="9" font-weight="bold">S</text>'
            )
        elif "stair" in ptype:
            parts.append(
                f'<rect x="{px-cell_px*0.35:.1f}" y="{py-cell_px*0.35:.1f}" '
                f'width="{cell_px*0.7:.1f}" height="{cell_px*0.7:.1f}" fill="#06b6d4" opacity="0.85"/>'
            )
        elif "trap" in ptype or "pit" in ptype:
            parts.append(
                f'<text x="{px:.1f}" y="{py+4:.1f}" text-anchor="middle" fill="#dc2626" '
                f'font-family="Consolas,monospace" font-size="11" font-weight="bold">X</text>'
            )
        else:
            parts.append(
                f'<rect x="{px-cell_px*0.28:.1f}" y="{py-cell_px*0.28:.1f}" '
                f'width="{cell_px*0.56:.1f}" height="{cell_px*0.56:.1f}" fill="#f59e0b" stroke="#78350f" stroke-width="1"/>'
            )

    # 6. Room bounding outlines & labels
    for st in states:
        sid = str(st.get("id") or "")
        bbox = st.get("bbox_cells")
        if isinstance(bbox, list) and len(bbox) == 4:
            bx, by, bw, bh = [int(v) for v in bbox]
            parts.append(
                f'<rect x="{pad + bx * cell_px}" y="{pad + by * cell_px}" '
                f'width="{bw * cell_px}" height="{bh * cell_px}" '
                f'fill="rgba(99,102,241,0.12)" stroke="#4f46e5" stroke-width="1.2"/>'
            )
        ctr = room_centers.get(sid)
        if ctr:
            tip = f"{sid}: {st.get('dims_ft') or ''} ({st.get('area_ft2') or '?'} sq ft)"
            parts.append(
                f'<g><title>{tip}</title>'
                f'<rect x="{ctr[0]-10:.1f}" y="{ctr[1]-7:.1f}" width="20" height="14" rx="3" fill="#0f172a" opacity="0.88"/>'
                f'<text x="{ctr[0]:.1f}" y="{ctr[1]+3.5:.1f}" text-anchor="middle" fill="#f8fafc" '
                f'font-family="Consolas,monospace" font-size="9.5" font-weight="bold">{sid}</text></g>'
            )

    # Footer legend
    parts.append(
        f'<text x="{pad}" y="{h_svg - 8}" fill="#9ca3af" font-family="Consolas,monospace" font-size="10">'
        f'Pure-Spec Redraw: {cols}x{rows} grid (1 sq = {cell_ft} ft) | {len(floor_rects)} sparse rects | {len(states)} rooms | {len(portals)} portals</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)
