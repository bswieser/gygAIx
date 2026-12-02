"""
Proposal-Driven Page Rationalization Agent (LLM Semantics + Deterministic OpenCV Geometry).

Evaluates a decoded rulebook page ("Does this layout, reading order, and Markdown make sense?")
and produces a safe, human-confirmable list of deterministic layout/OCR patches rather than
blindly auto-editing:
  1. OpenCV Uncovered-Ink Detector finds sizable ink regions outside all existing boxes
     (100% pixel-exact — the LLM never hallucinates raw pixel coordinates).
  2. Fast text-only LLM audit (`gemma4:latest`, `think=False`, ~3-5s) checks reading-order
     continuity, block role/intent accuracy, fragmented tables/paragraphs, garbled OCR, and
     whether any uncovered OpenCV ink regions represent missed content.
  3. Strict Proposal Sanitizer filters out hallucinated IDs or no-ops.
  4. Deterministic Patch Applier applies ONLY user-approved fixes (`retag`, `reorder`,
     `merge`, OpenCV gutter-snapped `split`, `add_box`, `delete`, `reocr`) so Studio can
     immediately follow up with incremental `Decode Changed`.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

from src.book_cursor import OllamaClient, pil_to_b64
from src.ifttt_rules import evaluate_ifttt_rules
from src.table_strategies import FlowCrossingOrderStrategy

VALID_ROLES = {
    "paragraph",
    "list",
    "header",
    "table",
    "illustration",
    "diagram",
    "map",
    "caption",
    "footnote",
    "note_or_legend",
    "running_header",
    "page_number",
    "noise",
}
META_ROLES = {"running_header", "page_number", "noise"}


def detect_uncovered_ink_regions(
    work_img: Image.Image,
    layout: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Deterministic OpenCV check for substantial ink clusters that fall OUTSIDE every
    existing bounding box in `layout["blocks"]`. Returns candidate bboxes in source
    coordinates so the Rationalization Agent can propose `add_box` with pixel accuracy.
    """
    meta = layout.get("page_metadata") or {}
    src_w = int(meta.get("source_width") or work_img.width)
    src_h = int(meta.get("source_height") or work_img.height)

    gray = cv2.cvtColor(np.array(work_img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    sx = w / float(max(1, src_w))
    sy = h / float(max(1, src_h))

    # Skip dark-inverted pages (e.g. full-bleed cover plates)
    if float(np.mean(gray < 110)) > 0.55:
        return []

    # Clean ink mask, trimming outer 14px scanner edges
    ink = (gray < 175).astype(np.uint8)
    edge_m = max(10, int(min(h, w) * 0.015))
    ink[:edge_m, :] = 0
    ink[-edge_m:, :] = 0
    ink[:, :edge_m] = 0
    ink[:, -edge_m:] = 0

    # Zero out all existing layout boxes (+6px safety margin)
    for b in layout.get("blocks") or []:
        bb = b.get("bbox")
        if not bb or len(bb) < 4:
            continue
        x1 = max(0, int(round(bb[0] * sx)) - 6)
        y1 = max(0, int(round(bb[1] * sy)) - 6)
        x2 = min(w, int(round(bb[2] * sx)) + 6)
        y2 = min(h, int(round(bb[3] * sy)) + 6)
        if x2 > x1 and y2 > y1:
            ink[y1:y2, x1:x2] = 0

    # Gently dilate horizontally to group words/lines into coherent missed blocks
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 7))
    merged = cv2.dilate(ink, ker, iterations=1)
    n_cc, _labels, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)

    candidates: list[dict[str, Any]] = []
    for cid in range(1, n_cc):
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = bw * bh
        if bw < 42 or bh < 14 or area < 900:
            continue
        # Reject ultra-thin scanner edge lines
        if (bw / float(max(1, bh)) > 28) or (bh / float(max(1, bw)) > 28):
            continue
        patch = ink[y : y + bh, x : x + bw]
        ink_pct = float(np.mean(patch)) if patch.size else 0.0
        if ink_pct < 0.04 or ink_pct > 0.85:
            continue

        # Convert back to source coordinates
        sb = [
            max(0, int(round(x / sx))),
            max(0, int(round(y / sy))),
            min(src_w, int(round((x + bw) / sx))),
            min(src_h, int(round((y + bh) / sy))),
        ]
        sug_role = "header" if bh < 26 and bw > 80 else ("illustration" if bh > 120 and ink_pct > 0.25 else "paragraph")
        candidates.append(
            {
                "candidate_id": f"cand_{len(candidates) + 1}",
                "bbox": sb,
                "width": sb[2] - sb[0],
                "height": sb[3] - sb[1],
                "ink_pct": round(ink_pct * 100.0, 1),
                "suggested_role": sug_role,
            }
        )

    # Sort largest/most prominent first, cap at 5 candidates
    candidates.sort(key=lambda c: c["width"] * c["height"], reverse=True)
    for i, c in enumerate(candidates[:5], start=1):
        c["candidate_id"] = f"cand_{i}"
    return candidates[:5]


def _find_best_gutter_split(
    work_img: Optional[Image.Image],
    layout: dict[str, Any],
    bbox: list[int],
    axis: str = "horizontal",
) -> tuple[list[int], list[int]]:
    """
    Splits a source-coordinate `bbox` into two sub-boxes snapped to the widest whitespace
    gutter valley in OpenCV (never slicing through text ink!). Falls back to clean midpoint.
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw, bh = x2 - x1, y2 - y1
    if work_img is None or bw < 20 or bh < 20:
        if axis == "vertical":
            mx = (x1 + x2) // 2
            return [x1, y1, mx, y2], [mx, y1, x2, y2]
        my = (y1 + y2) // 2
        return [x1, y1, x2, my], [x1, my, x2, y2]

    meta = layout.get("page_metadata") or {}
    src_w = int(meta.get("source_width") or work_img.width)
    src_h = int(meta.get("source_height") or work_img.height)
    gray = cv2.cvtColor(np.array(work_img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    sx = w / float(max(1, src_w))
    sy = h / float(max(1, src_h))

    gx1, gy1 = max(0, int(round(x1 * sx))), max(0, int(round(y1 * sy)))
    gx2, gy2 = min(w, int(round(x2 * sx))), min(h, int(round(y2 * sy)))
    roi = (gray[gy1:gy2, gx1:gx2] < 175).astype(np.float32)
    if roi.size == 0:
        my = (y1 + y2) // 2
        return [x1, y1, x2, my], [x1, my, x2, y2]

    if axis == "vertical":
        proj = roi.mean(axis=0)
        lo, hi = int(len(proj) * 0.2), int(len(proj) * 0.8)
        if hi <= lo:
            mx = (x1 + x2) // 2
        else:
            cut_rel = lo + int(np.argmin(proj[lo:hi]))
            mx = x1 + int(round(cut_rel / sx))
        mx = max(x1 + 10, min(x2 - 10, mx))
        return [x1, y1, mx, y2], [mx, y1, x2, y2]

    proj = roi.mean(axis=1)
    lo, hi = int(len(proj) * 0.15), int(len(proj) * 0.85)
    if hi <= lo:
        my = (y1 + y2) // 2
    else:
        cut_rel = lo + int(np.argmin(proj[lo:hi]))
        my = y1 + int(round(cut_rel / sy))
    my = max(y1 + 10, min(y2 - 10, my))
    return [x1, y1, x2, my], [x1, my, x2, y2]


def _summarize_block_for_audit(lb: dict[str, Any], db: Optional[dict[str, Any]], rh_text: str = "") -> dict[str, Any]:
    content = (db.get("content") or "").strip() if db else ""
    if not content and lb.get("role") == "running_header" and rh_text:
        content = rh_text
    if len(content) > 340:
        preview = content[:220] + " ... " + content[-100:]
    else:
        preview = content
    return {
        "id": lb["id"],
        "role": lb["role"],
        "order": lb.get("reading_order"),
        "bbox": lb.get("bbox"),
        "chars": len(content),
        "preview": preview,
    }


def _safe_json_loads(raw: str) -> Optional[dict[str, Any]]:
    if not raw:
        return None
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.S | re.I).strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt).strip()
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def _sanitize_proposals(
    raw_fixes: Any,
    layout: dict[str, Any],
    uncovered: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Validates every LLM-proposed fix against real block IDs and OpenCV candidate IDs."""
    by_id = {b["id"]: b for b in (layout.get("blocks") or [])}
    cand_by_id = {c["candidate_id"]: c for c in uncovered}
    clean: list[dict[str, Any]] = []

    for f in raw_fixes or []:
        if not isinstance(f, dict):
            continue
        op = str(f.get("op") or "").strip().lower()
        reason = str(f.get("reason") or "").strip()[:240]

        if op == "retag":
            bid = str(f.get("block_id") or "").split(":")[-1].strip()
            new_role = str(f.get("new_role") or "").strip().lower()
            rel_to = str(f.get("relates_to") or "").split(":")[-1].strip() or None
            if rel_to and rel_to not in by_id:
                rel_to = None
            if bid in by_id and new_role in VALID_ROLES and (by_id[bid]["role"] != new_role or rel_to):
                old_role = by_id[bid]["role"]
                item = {
                    "op": "retag",
                    "block_id": bid,
                    "old_role": old_role,
                    "new_role": new_role,
                    "reason": reason,
                    "summary": (
                        f"Retag {bid}: {old_role} -> {new_role} (linked to {rel_to})"
                        if rel_to
                        else f"Retag {bid}: {old_role} -> {new_role}"
                    ),
                    "highlight_ids": [bid, rel_to] if rel_to else [bid],
                }
                if rel_to:
                    item["relates_to"] = rel_to
                clean.append(item)
        elif op == "link_note":
            bid = str(f.get("block_id") or "").split(":")[-1].strip()
            tid = str(f.get("table_id") or f.get("relates_to") or "").split(":")[-1].strip()
            if bid in by_id and tid in by_id and bid != tid:
                clean.append(
                    {
                        "op": "link_note",
                        "block_id": bid,
                        "table_id": tid,
                        "new_role": "note_or_legend",
                        "reason": reason,
                        "summary": f"Link {bid} as table note_or_legend -> {tid}",
                        "highlight_ids": [bid, tid],
                    }
                )
        elif op == "reorder_all":
            ordered_ids = [
                str(x).split(":")[-1].strip()
                for x in (f.get("ordered_ids") or [])
                if str(x).split(":")[-1].strip() in by_id and by_id[str(x).split(":")[-1].strip()]["role"] not in META_ROLES
            ]
            if len(ordered_ids) >= 2:
                clean.append(
                    {
                        "op": "reorder_all",
                        "ordered_ids": list(dict.fromkeys(ordered_ids)),
                        "reason": reason,
                        "summary": f"Reorder {len(ordered_ids)} blocks into clean reading order",
                        "highlight_ids": ordered_ids[:4],
                    }
                )

        elif op == "reorder":
            bid = str(f.get("block_id") or "").split(":")[-1].strip()
            after_raw = f.get("after_block_id")
            after_id = str(after_raw).split(":")[-1].strip() if after_raw is not None else "START"
            if bid in by_id and not (by_id[bid]["role"] in META_ROLES):
                if after_id.upper() in ("START", "NONE", "NULL", ""):
                    clean.append(
                        {
                            "op": "reorder",
                            "block_id": bid,
                            "after_block_id": None,
                            "reason": reason,
                            "summary": f"Move {bid} to #1 (start of page)",
                            "highlight_ids": [bid],
                        }
                    )
                elif after_id in by_id and after_id != bid and not (by_id[after_id]["role"] in META_ROLES):
                    clean.append(
                        {
                            "op": "reorder",
                            "block_id": bid,
                            "after_block_id": after_id,
                            "reason": reason,
                            "summary": f"Move {bid} right after {after_id}",
                            "highlight_ids": [bid, after_id],
                        }
                    )
        elif op == "merge":
            raw_ids = f.get("block_ids") or []
            bids = [str(x).split(":")[-1].strip() for x in raw_ids if str(x).split(":")[-1].strip() in by_id]
            bids = list(dict.fromkeys(bids))
            new_role = str(f.get("new_role") or (by_id[bids[0]]["role"] if bids else "paragraph")).strip().lower()
            if len(bids) >= 2 and new_role in VALID_ROLES:
                clean.append(
                    {
                        "op": "merge",
                        "block_ids": bids,
                        "new_role": new_role,
                        "reason": reason,
                        "summary": f"Merge {' + '.join(bids)} -> {new_role}",
                        "highlight_ids": bids,
                    }
                )
        elif op == "split":
            bid = str(f.get("block_id") or "").split(":")[-1].strip()
            axis = str(f.get("axis") or "horizontal").strip().lower()
            if axis not in ("horizontal", "vertical"):
                axis = "horizontal"
            if bid in by_id:
                clean.append(
                    {
                        "op": "split",
                        "block_id": bid,
                        "axis": axis,
                        "reason": reason,
                        "summary": f"Split {bid} ({axis} at OpenCV gutter)",
                        "highlight_ids": [bid],
                    }
                )
        elif op == "add_box":
            cid = str(f.get("candidate_id") or "").strip()
            role = str(f.get("role") or "paragraph").strip().lower()
            if cid in cand_by_id and role in VALID_ROLES:
                cand = cand_by_id[cid]
                clean.append(
                    {
                        "op": "add_box",
                        "candidate_id": cid,
                        "bbox": cand["bbox"],
                        "role": role,
                        "reason": reason,
                        "summary": f"Add missing {role} box at {cand['bbox']} ({cand['ink_pct']}% ink)",
                        "highlight_ids": [],
                    }
                )
        elif op == "delete":
            bid = str(f.get("block_id") or "").split(":")[-1].strip()
            if bid in by_id:
                clean.append(
                    {
                        "op": "delete",
                        "block_id": bid,
                        "reason": reason,
                        "summary": f"Delete noise/duplicate {bid}",
                        "highlight_ids": [bid],
                    }
                )
        elif op == "reocr":
            bid = str(f.get("block_id") or "").split(":")[-1].strip()
            if bid in by_id and by_id[bid]["role"] not in META_ROLES:
                clean.append(
                    {
                        "op": "reocr",
                        "block_id": bid,
                        "reason": reason,
                        "summary": f"Re-OCR {bid} (garbled or truncated text)",
                        "highlight_ids": [bid],
                    }
                )

    return clean[:8]


def _render_rationalizer_overlay(
    work_img: Optional[Image.Image],
    layout: dict[str, Any],
    max_dim: int = 1180,
) -> Optional[str]:
    """
    Renders a compact Side-by-Side Scaled AI Visual Diff image:
      - LEFT panel: Clean original page scan (unobstructed view of grouped headers, rules, `*` notes).
      - RIGHT panel: Annotated layout overlay (translucent role tints, numbered borders, flow arrows).
    Comparing Left vs. Right lets multimodal `gemma4` visually spot detached table headers,
    unmerged small table cells, orphaned table notes, swallowed art, and crossing flow lines.
    """
    if work_img is None:
        return None
    meta = layout.get("page_metadata") or {}
    src_w = int(meta.get("source_width") or work_img.width)
    src_h = int(meta.get("source_height") or work_img.height)
    rgb = np.array(work_img.convert("RGB"))
    h, w = rgb.shape[:2]
    sx = w / float(max(1, src_w))
    sy = h / float(max(1, src_h))

    role_rgb = {
        "paragraph": (59, 130, 246),
        "list": (34, 211, 238),
        "header": (245, 158, 11),
        "table": (16, 185, 129),
        "illustration": (236, 72, 153),
        "map": (244, 63, 94),
        "diagram": (168, 85, 247),
        "caption": (20, 184, 166),
        "footnote": (148, 163, 184),
        "note_or_legend": (234, 179, 8),
        "running_header": (100, 116, 139),
        "page_number": (100, 116, 139),
    }

    canvas = rgb.copy()
    tint_layer = rgb.copy()
    body = sorted(
        [b for b in (layout.get("blocks") or []) if b.get("role") not in META_ROLES],
        key=lambda b: (b.get("reading_order") if b.get("reading_order") is not None else 9999),
    )

    for b in layout.get("blocks") or []:
        bb = b.get("bbox")
        if not bb or len(bb) < 4:
            continue
        x1, y1 = int(round(bb[0] * sx)), int(round(bb[1] * sy))
        x2, y2 = int(round(bb[2] * sx)), int(round(bb[3] * sy))
        col = role_rgb.get(b.get("role") or "paragraph", (59, 130, 246))
        cv2.rectangle(tint_layer, (x1, y1), (x2, y2), col, -1)

    # Blend subtle 15% translucent role fill so underlying text stays readable while role zones pop!
    canvas = cv2.addWeighted(tint_layer, 0.15, canvas, 0.85, 0)

    for b in layout.get("blocks") or []:
        bb = b.get("bbox")
        if not bb or len(bb) < 4:
            continue
        x1, y1 = int(round(bb[0] * sx)), int(round(bb[1] * sy))
        x2, y2 = int(round(bb[2] * sx)), int(round(bb[3] * sy))
        role = b.get("role") or "paragraph"
        col = role_rgb.get(role, (59, 130, 246))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
        ord_num = b.get("reading_order")
        role_tag = "tbl" if role == "table" else ("note" if role == "note_or_legend" else role[:4])
        lbl = f"#{ord_num} {b['id']}[{role_tag}]" if ord_num is not None else f"{b['id']}[{role_tag}]"
        cv2.putText(canvas, lbl, (x1 + 3, max(12, y1 + 13)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    # Draw reading-order flow arrows (highlight backward jumps in bright red!)
    for i in range(len(body) - 1):
        a, b = body[i]["bbox"], body[i + 1]["bbox"]
        p1 = (int(round(0.5 * (a[0] + a[2]) * sx)), int(round(0.5 * (a[1] + a[3]) * sy)))
        p2 = (int(round(0.5 * (b[0] + b[2]) * sx)), int(round(0.5 * (b[1] + b[3]) * sy)))
        aw, bw = max(1, a[2] - a[0]), max(1, b[2] - b[0])
        x_ov = max(0, min(a[2], b[2]) - max(a[0], b[0])) / float(min(aw, bw))
        is_back = (x_ov >= 0.40 and b[1] < a[1] - 12)
        arrow_col = (239, 68, 68) if is_back else (6, 182, 212)
        cv2.arrowedLine(canvas, p1, p2, arrow_col, 2, tipLength=0.12)

    # Build clean side-by-side diff banner + divider: [LEFT: ORIGINAL] | [RIGHT: LAYOUT OVERLAY]
    banner_h = max(24, int(h * 0.032))
    gap_w = max(8, int(w * 0.015))
    comp = np.full((h + banner_h, w * 2 + gap_w, 3), 24, dtype=np.uint8)
    comp[banner_h:, :w] = rgb
    comp[banner_h:, w + gap_w :] = canvas
    cv2.putText(comp, "LEFT: ORIGINAL PAGE (CLEAN)", (10, banner_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (226, 232, 240), 1, cv2.LINE_AA)
    cv2.putText(comp, "RIGHT: CURRENT LAYOUT OVERLAY (DIFF TARGET)", (w + gap_w + 10, banner_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (56, 189, 248), 1, cv2.LINE_AA)

    pil_ov = Image.fromarray(comp)
    return pil_to_b64(pil_ov, hard_max_dim=max_dim)


def _build_deterministic_pre_audit(
    layout: dict[str, Any],
    decoded: Optional[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    """
    Deterministic geometric & structural pre-audit so Rationalization NEVER falsely returns
    `makes_sense: true` on scrambled reading orders, giant monster boxes, or untagged dice tables.
    """
    pm = layout.get("page_metadata") or {}
    src_w = int(pm.get("source_width") or 800)
    src_h = int(pm.get("source_height") or 1000)
    blocks = layout.get("blocks") or []
    dec_by_short = {b["id"].split(":")[-1]: b for b in ((decoded or {}).get("blocks") or [])}

    alerts: list[str] = []
    det_fixes: list[dict[str, Any]] = []

    # 1. Geometric Reading-Order Flow-Crossing Audit (catches p-172 & p-174 instantly!)
    flow = FlowCrossingOrderStrategy.audit_reading_order(blocks, src_w, src_h)
    if not flow["is_clean"] and flow.get("order_differs"):
        alerts.append(
            f"Scrambled reading order detected geometrically (energy={flow['energy']}: "
            f"{len(flow['backward_col_jumps'])} backward column jump(s), "
            f"{flow['column_zigzags']} L/R zigzag(s), {flow['segment_crossings']} flow line crossing(s))."
        )
        det_fixes.append(
            {
                "op": "reorder_all",
                "ordered_ids": flow["suggested_order"],
                "reason": (
                    f"Fix reading order via zone 2-column sort (removes {len(flow['backward_col_jumps'])} "
                    f"backward jump(s), {flow['column_zigzags']} zigzag(s), {flow['segment_crossings']} crossing(s))."
                ),
                "summary": f"Fix scrambled reading order ({len(flow['backward_col_jumps'])} backward jumps, {flow['segment_crossings']} crossings)",
                "highlight_ids": [j["to_id"] for j in flow["backward_col_jumps"]],
            }
        )

    # 2. Oversized monster `paragraph` boxes swallowing multiple columns/art (catches p-173:block_9 & p-174:block_38!)
    for lb in blocks:
        role = lb.get("role")
        if role in META_ROLES or role in ("illustration", "map", "table"):
            continue
        x1, y1, x2, y2 = lb["bbox"]
        bw, bh = x2 - x1, y2 - y1
        db = dec_by_short.get(lb["id"])
        txt = (db.get("content") or "").strip() if db else ""
        if bw > src_w * 0.72 and bh > src_h * 0.30:
            alerts.append(
                f"Oversized full-width `{role}` box {lb['id']} ({int(bw*100/src_w)}% W x {int(bh*100/src_h)}% H, {len(txt)}c) "
                "likely swallows multiple columns, tables, or an illustration."
            )
            det_fixes.append(
                {
                    "op": "split",
                    "block_id": lb["id"],
                    "axis": "vertical" if bw >= bh else "horizontal",
                    "reason": f"Oversized {role} block {lb['id']} spans {int(bw*100/src_w)}%W x {int(bh*100/src_h)}%H.",
                    "summary": f"Split oversized {lb['id']} ({'vertical' if bw >= bh else 'horizontal'} at OpenCV gutter)",
                    "highlight_ids": [lb["id"]],
                }
            )
        # 3. Un-tagged dice table sitting inside a `paragraph` (e.g. p-173:block_6, block_7)
        elif role == "paragraph" and txt:
            dice_rows = len(re.findall(r"(?m)^\s*(?:\d{1,2}\s*[-–]\s*\d{1,2}|\d{1,2})\s{2,}\S", txt))
            if dice_rows >= 3 or (re.search(r"\bTABLE\s+[IVX0-9]+", txt) and re.search(r"\bDie\b", txt)):
                alerts.append(f"Block {lb['id']} is tagged `paragraph` but contains tabular dice rows ({dice_rows} rows).")
                det_fixes.append(
                    {
                        "op": "retag",
                        "block_id": lb["id"],
                        "old_role": "paragraph",
                        "new_role": "table",
                        "reason": f"Contains structured dice table rows ({dice_rows} rows) currently tagged as paragraph.",
                        "summary": f"Retag {lb['id']}: paragraph -> table",
                        "highlight_ids": [lb["id"]],
                    }
                )
        # 4. Empty body block with 0 chars (e.g., p-172 coalesced ghost blocks!)
        if db is not None and len(txt) == 0 and role not in ("illustration", "map", "diagram"):
            alerts.append(f"Body block {lb['id']} ({role}) has 0 decoded characters.")
            det_fixes.append(
                {
                    "op": "reocr",
                    "block_id": lb["id"],
                    "reason": f"Block {lb['id']} has empty decoded text.",
                    "summary": f"Re-OCR empty block {lb['id']}",
                    "highlight_ids": [lb["id"]],
                }
            )

    return alerts, det_fixes, flow


def rationalize_page(
    layout: dict[str, Any],
    decoded: Optional[dict[str, Any]],
    work_img: Optional[Image.Image],
    client: OllamaClient,
    model: str = "gemma4:latest",
    ifttt_rules: Optional[list[dict[str, Any]]] = None,
    book_id: str = "",
) -> dict[str, Any]:
    """
    Runs the Vision-Enabled Rationalization Agent on a page:
      - Deterministic geometric pre-audit (flow-crossing energy, oversized monster boxes, untagged dice tables, empty blocks)
      - Human-learned IFTTT rules (`mode in ("propose", "auto_apply")`)
      - OpenCV uncovered-ink audit (pixel-exact)
      - Vision-enabled `gemma4` audit on an annotated 820px box+flow overlay (`think=False`)
    Returns a structured, human-confirmable rationalization report.
    """
    t0 = time.time()
    uncovered = detect_uncovered_ink_regions(work_img, layout) if work_img is not None else []
    det_alerts, det_fixes, flow_diag = _build_deterministic_pre_audit(layout, decoded)
    if ifttt_rules:
        ifttt_hits = evaluate_ifttt_rules(layout, decoded, ifttt_rules, book_id=book_id, modes=("propose", "auto_apply"))
        for ih in ifttt_hits:
            det_alerts.append(ih["summary"])
            if ih["op"] != "flag":
                det_fixes.append(ih)
    pre_ocr_mode = decoded is None
    overlay_b64 = _render_rationalizer_overlay(work_img, layout, max_dim=980 if pre_ocr_mode else 1180)

    dec_by_short = {b["id"].split(":")[-1]: b for b in ((decoded or {}).get("blocks") or [])}
    rh_texts = (decoded or {}).get("running_headers") or []
    all_lblocks = layout.get("blocks") or []
    rh_sorted = sorted([b for b in all_lblocks if b["role"] == "running_header"], key=lambda b: b["bbox"][0])

    body_lblocks = sorted(
        [b for b in all_lblocks if b["role"] not in META_ROLES],
        key=lambda b: (b.get("reading_order") if b.get("reading_order") is not None else 9999),
    )
    meta_lblocks = [b for b in all_lblocks if b["role"] in META_ROLES]

    block_summaries = []
    for lb in body_lblocks:
        block_summaries.append(_summarize_block_for_audit(lb, dec_by_short.get(lb["id"])))
    for mb in meta_lblocks:
        rh_txt = ""
        if mb["role"] == "running_header":
            r_idx = next((i for i, x in enumerate(rh_sorted) if x["id"] == mb["id"]), 0)
            rh_txt = rh_texts[r_idx] if r_idx < len(rh_texts) else (rh_texts[0] if rh_texts else "")
        block_summaries.append(_summarize_block_for_audit(mb, dec_by_short.get(mb["id"]), rh_text=rh_txt))

    pm = layout.get("page_metadata") or {}
    payload_str = json.dumps(
        {
            "page_id": pm.get("page_id"),
            "printed_page": (decoded or {}).get("printed_page"),
            "page_type": pm.get("page_type"),
            "rotation_deg": pm.get("body_rotation_deg", 0),
            "page_size": [pm.get("source_width"), pm.get("source_height")],
            "running_headers": rh_texts,
            "deterministic_alerts": det_alerts,
            "flow_crossing_energy": flow_diag.get("energy", 0),
            "blocks": block_summaries,
            "uncovered_ink_candidates": uncovered,
        },
        ensure_ascii=False,
    )

    pre_ocr_clause = (
        "\nPRE-OCR LAYOUT-ONLY MODE: OCR has NOT been run yet, so `chars: 0` / empty text previews are NORMAL and NOT a defect! "
        "Do NOT propose `reocr` and do NOT complain about missing text. Judge ONLY box boundaries, block roles (`table`/`header`/`note_or_legend`/`list`/`illustration`/`paragraph`), and reading-order arrows (LEFT vs RIGHT). "
        "If the boxes and roles are mostly right (80/20 rule), return `makes_sense: true` with `proposed_fixes: []`!\n"
        if pre_ocr_mode
        else ""
    )

    prompt = (
        "You are a meticulous tabletop RPG rulebook Quality Assurance (Visual Diff Rationalization) Agent.\n"
        "You are given a SIDE-BY-SIDE IMAGE comparing:\n"
        "  - LEFT: Clean original scanned page (unobstructed view of grouped table headers, rules, shading, and `*`/NOTE footnotes).\n"
        "  - RIGHT: Current layout overlay (role-tinted boxes + #N id[role] labels + cyan/red reading-order arrows).\n"
        "Plus the structured block JSON and deterministic geometry alerts.\n"
        "Perform a visual diff (LEFT vs RIGHT) and answer: DOES THIS PAGE LAYOUT, TABLE STRUCTURE, READING ORDER, AND OCR MAKE SENSE?\n"
        f"{pre_ocr_clause}\n"
        "CHECK FOR REAL DEFECTS ONLY (do NOT nitpick minor wording):\n"
        "1. Table Structure & Column Headers: On the LEFT, does a table have a detached multi-row COLUMN header (e.g., level brackets `1-3  4-6`) cut off above the green `table` box on the RIGHT? -> propose `merge` (new_role='table'). "
        "IMPORTANT: Keep Table TITLES (e.g. 'I.A. ATTACK MATRIX...', 'TABLE VIII...') as SEPARATE `header` blocks — NEVER propose merging a Table Title into the `table` body!\n"
        "2. Misclassified Tables / Unmerged Small Units: Is a shaded or ruled table on the LEFT wrongly tagged `illustration` or `paragraph` on the RIGHT (`retag` -> `table`), OR shattered into 2+ small boxes (`merge` -> `table`)?\n"
        "3. Table Notes, Footnotes & Lists: Is a note directly below a table swallowed inside the table (`split`), "
        "left as an unlinked `paragraph` instead of `note_or_legend` (`link_note`), OR is a bulleted/numbered list shattered into 3+ single-line boxes (`merge` with new_role='list')?\n"
        "4. Reading Order: Look at the arrows on the RIGHT! Red arrows, crossing arrows, or L->R->L zigzags mean reading order is broken.\n"
        "5. Role / Oversized Boxes / Empty OCR / Missed Ink: Lookup table tagged `paragraph` (`retag`), giant box swallowing 2 columns or art (`split`), 0-char or garbled body block (`reocr`), or missed ink (`add_box`).\n\n"
        "STRICT RULES:\n"
        "- NEVER return `makes_sense: true` if `deterministic_alerts` is non-empty or if LEFT vs RIGHT shows detached table headers, unmerged table cells, swallowed art, or crossing red flow arrows!\n"
        "- ONLY reference exact `id` values from `blocks` and exact `candidate_id` values from `uncovered_ink_candidates`.\n"
        "- Allowed ops in `proposed_fixes`:\n"
        '  {"op":"retag","block_id":"block_1","new_role":"table","reason":"..."}\n'
        '  {"op":"link_note","block_id":"block_9","table_id":"block_8","reason":"Footnote/legend explaining table block_8"}\n'
        '  {"op":"reorder","block_id":"block_9","after_block_id":"block_6","reason":"..."}  (use null for #1)\n'
        '  {"op":"merge","block_ids":["block_4","block_5"],"new_role":"table","reason":"..."}\n'
        '  {"op":"split","block_id":"block_7","axis":"horizontal","reason":"..."}\n'
        '  {"op":"add_box","candidate_id":"cand_1","role":"paragraph","reason":"..."}\n'
        '  {"op":"delete","block_id":"block_12","reason":"..."}\n'
        '  {"op":"reocr","block_id":"block_3","reason":"..."}\n\n'
        "Return ONLY strict JSON:\n"
        '{"makes_sense": true/false, "confidence": 0.0-1.0, "verdict": "1-2 sentence summary", '
        '"issues": ["..."], "proposed_fixes": [...]}\n\n'
        f"PAGE DATA:\n{payload_str}"
    )

    raw = client.chat(
        model=model,
        prompt=prompt,
        images_b64=[overlay_b64] if overlay_b64 else None,
        temperature=0.0,
        num_ctx=8192,
        num_predict=650 if pre_ocr_mode else 1100,
        json_mode=True,
        think=False,
    )
    parsed = _safe_json_loads(raw) or {}
    llm_fixes = _sanitize_proposals(parsed.get("proposed_fixes"), layout, uncovered)
    if pre_ocr_mode:
        llm_fixes = [f for f in llm_fixes if f.get("op") != "reocr"]

    # Merge deterministic structural fixes (deduplicated) ahead of LLM fixes so real geometry bugs are NEVER missed!
    fixes: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for df in det_fixes:
        k = (df["op"], str(df.get("block_id") or df.get("op")))
        if k not in seen_keys:
            seen_keys.add(k)
            fixes.append(df)
    for lf in llm_fixes:
        # Skip single-block `reorder` if deterministic `reorder_all` already covers the whole page
        if lf["op"] == "reorder" and ("reorder_all", "reorder_all") in seen_keys:
            continue
        k = (lf["op"], str(lf.get("block_id") or lf.get("candidate_id") or lf.get("block_ids")))
        if k not in seen_keys:
            seen_keys.add(k)
            fixes.append(lf)
    fixes = fixes[:10]

    llm_issues = [str(x).strip() for x in (parsed.get("issues") or []) if str(x).strip()]
    issues = list(dict.fromkeys(det_alerts + llm_issues))[:10]
    makes_sense = bool(parsed.get("makes_sense", len(fixes) == 0 and len(issues) == 0))
    if fixes or det_alerts:
        makes_sense = False
    try:
        conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.85))))
    except Exception:
        conf = 0.85

    verdict = str(parsed.get("verdict") or "").strip()
    if det_alerts and (not verdict or "no obvious" in verdict.lower() or "logically structured" in verdict.lower()):
        verdict = f"Deterministic + visual audit flagged {len(det_alerts)} structural defect(s): {det_alerts[0]}"
    elif not verdict:
        verdict = "Page layout and reading order look coherent." if makes_sense else "Potential layout/OCR issues detected."

    return {
        "makes_sense": makes_sense,
        "confidence": round(conf, 2),
        "verdict": verdict,
        "issues": issues,
        "proposed_fixes": fixes,
        "uncovered_candidates": uncovered,
        "flow_audit": {
            "energy": flow_diag.get("energy", 0),
            "backward_jumps": len(flow_diag.get("backward_col_jumps") or []),
            "zigzags": flow_diag.get("column_zigzags", 0),
            "crossings": flow_diag.get("segment_crossings", 0),
        },
        "vision_overlay_used": bool(overlay_b64),
        "visual_diff_side_by_side": bool(overlay_b64),
        "model": model,
        "elapsed_s": round(time.time() - t0, 2),
        "timestamp": int(time.time()),
    }


def apply_rationalization_fixes(
    layout: dict[str, Any],
    fixes: list[dict[str, Any]],
    work_img: Optional[Image.Image] = None,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """
    Deterministically applies user-approved rationalization fixes to a copy of `layout["blocks"]`.
    Returns `(updated_blocks, force_reocr_short_ids, applied_log)`.
    """
    blocks = [dict(b, bbox=list(b["bbox"]), meta=dict(b.get("meta") or {})) for b in (layout.get("blocks") or [])]
    pm = layout.get("page_metadata") or {}
    page_h = int(pm.get("source_height") or 1000)
    rot_deg = int(pm.get("body_rotation_deg") or 0)
    force_reocr_ids: list[str] = []
    applied_log: list[str] = []

    def normalize_orders():
        body = [b for b in blocks if b["role"] not in META_ROLES]
        for b in blocks:
            if b["role"] in META_ROLES:
                b["reading_order"] = None
        body.sort(key=lambda b: (b.get("reading_order") if b.get("reading_order") is not None else 9999))
        for i, b in enumerate(body, start=1):
            b["reading_order"] = i

    normalize_orders()

    for idx, fix in enumerate(fixes):
        op = str(fix.get("op") or "").lower()

        if op == "retag":
            bid = fix.get("block_id")
            new_role = fix.get("new_role")
            rel_to = fix.get("relates_to")
            blk = next((b for b in blocks if b["id"] == bid), None)
            if blk and new_role in VALID_ROLES:
                was_meta = blk["role"] in META_ROLES
                blk["role"] = new_role
                if rel_to:
                    blk["relates_to"] = rel_to
                if was_meta and new_role not in META_ROLES:
                    blk["reading_order"] = 0 if blk["bbox"][1] < page_h * 0.25 else 9998
                normalize_orders()
                applied_log.append(f"Retagged {bid} -> {new_role}" + (f" (linked to {rel_to})" if rel_to else ""))

        elif op == "link_note":
            bid = fix.get("block_id")
            tid = fix.get("table_id") or fix.get("relates_to")
            blk = next((b for b in blocks if b["id"] == bid), None)
            if blk and tid:
                blk["role"] = "note_or_legend"
                blk["relates_to"] = tid
                normalize_orders()
                applied_log.append(f"Linked {bid} as note_or_legend -> {tid}")

        elif op == "reorder_all":
            ordered_ids = [str(x).split(":")[-1].strip() for x in (fix.get("ordered_ids") or [])]
            rank = {bid: i + 1 for i, bid in enumerate(ordered_ids)}
            body = [b for b in blocks if b["role"] not in META_ROLES]
            body.sort(key=lambda b: rank.get(b["id"], 9999))
            for i, b in enumerate(body, start=1):
                b["reading_order"] = i
            applied_log.append(f"Reordered {len(body)} body blocks into clean zone 2-column order")

        elif op == "reorder":
            bid = fix.get("block_id")
            after_id = fix.get("after_block_id")
            body = [b for b in blocks if b["role"] not in META_ROLES]
            body.sort(key=lambda b: b.get("reading_order") or 9999)
            src = next((b for b in body if b["id"] == bid), None)
            if src:
                body = [b for b in body if b["id"] != bid]
                if not after_id:
                    body.insert(0, src)
                else:
                    a_idx = next((i for i, b in enumerate(body) if b["id"] == after_id), len(body) - 1)
                    body.insert(a_idx + 1, src)
                for i, b in enumerate(body, start=1):
                    b["reading_order"] = i
                applied_log.append(f"Reordered {bid} after {after_id or 'START'}")

        elif op == "merge":
            bids = list(fix.get("block_ids") or [])
            targets = [b for b in blocks if b["id"] in bids]
            if len(targets) >= 2:
                x1 = min(b["bbox"][0] for b in targets)
                y1 = min(b["bbox"][1] for b in targets)
                x2 = max(b["bbox"][2] for b in targets)
                y2 = max(b["bbox"][3] for b in targets)
                min_ord = min((b.get("reading_order") or 9999) for b in targets)
                keep = targets[0]
                keep["bbox"] = [x1, y1, x2, y2]
                keep["role"] = fix.get("new_role") or keep["role"]
                keep["reading_order"] = 1 if min_ord == 9999 else min_ord
                drop_ids = {b["id"] for b in targets[1:]}
                blocks = [b for b in blocks if b["id"] not in drop_ids]
                normalize_orders()
                applied_log.append(f"Merged {'+'.join(bids)} -> {keep['id']} ({keep['role']})")

        elif op == "split":
            bid = fix.get("block_id")
            axis = fix.get("axis") or "horizontal"
            blk = next((b for b in blocks if b["id"] == bid), None)
            if blk:
                bb1, bb2 = _find_best_gutter_split(work_img, layout, blk["bbox"], axis=axis)
                ord_orig = blk.get("reading_order") or 1
                blk["bbox"] = bb1
                new_id = f"{bid}_split_{idx + 1}"
                blocks.append(
                    {
                        "id": new_id,
                        "role": blk["role"],
                        "bbox": bb2,
                        "reading_order": ord_orig + 0.5,
                        "orientation_deg": blk.get("orientation_deg", rot_deg),
                        "density_pct": 0.0,
                        "meta": {},
                    }
                )
                normalize_orders()
                applied_log.append(f"Split {bid} ({axis}) -> {bid} + {new_id}")

        elif op == "add_box":
            bb = fix.get("bbox")
            role = fix.get("role") or "paragraph"
            if isinstance(bb, list) and len(bb) == 4 and role in VALID_ROLES:
                new_id = f"block_rat_{int(time.time()) % 100000}_{idx + 1}"
                blocks.append(
                    {
                        "id": new_id,
                        "role": role,
                        "bbox": [int(round(v)) for v in bb],
                        "reading_order": 9998,
                        "orientation_deg": rot_deg,
                        "density_pct": 0.0,
                        "meta": {},
                    }
                )
                normalize_orders()
                applied_log.append(f"Added {new_id} ({role}) at {bb}")

        elif op == "delete":
            bid = fix.get("block_id")
            before = len(blocks)
            blocks = [b for b in blocks if b["id"] != bid]
            if len(blocks) < before:
                normalize_orders()
                applied_log.append(f"Deleted {bid}")

        elif op == "reocr":
            bid = fix.get("block_id")
            if any(b["id"] == bid for b in blocks):
                force_reocr_ids.append(bid)
                applied_log.append(f"Queued re-OCR on {bid}")

    normalize_orders()
    return blocks, force_reocr_ids, applied_log
