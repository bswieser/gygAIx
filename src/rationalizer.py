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

from src.book_cursor import OllamaClient

VALID_ROLES = {
    "paragraph",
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
            if bid in by_id and new_role in VALID_ROLES and by_id[bid]["role"] != new_role:
                old_role = by_id[bid]["role"]
                clean.append(
                    {
                        "op": "retag",
                        "block_id": bid,
                        "old_role": old_role,
                        "new_role": new_role,
                        "reason": reason,
                        "summary": f"Retag {bid}: {old_role} -> {new_role}",
                        "highlight_ids": [bid],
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


def rationalize_page(
    layout: dict[str, Any],
    decoded: Optional[dict[str, Any]],
    work_img: Optional[Image.Image],
    client: OllamaClient,
    model: str = "gemma4:latest",
) -> dict[str, Any]:
    """
    Runs the Rationalization Agent on a page:
      - OpenCV uncovered-ink audit (pixel-exact)
      - Fast text-only `gemma4` semantic & layout coherence audit (`think=False`)
    Returns a structured, human-confirmable rationalization report.
    """
    t0 = time.time()
    uncovered = detect_uncovered_ink_regions(work_img, layout) if work_img is not None else []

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
            "blocks": block_summaries,
            "uncovered_ink_candidates": uncovered,
        },
        ensure_ascii=False,
    )

    prompt = (
        "You are a meticulous tabletop RPG rulebook Quality Assurance (Rationalization) Agent.\n"
        "Inspect the layout blocks, reading order, metadata blocks, decoded OCR previews, and any OpenCV uncovered-ink "
        "candidates for this single page, and answer one question: DOES THIS PAGE MAKE SENSE?\n\n"
        "CHECK FOR REAL DEFECTS ONLY (do NOT nitpick minor stylistic wording):\n"
        "1. Reading Order: Is a sentence or column cut out of order (e.g. block #8 continues #5 instead of #7)?\n"
        "2. Role / Intent Errors: Is a `running_header` actually a real section heading or body paragraph? "
        "Is a real running header accidentally inside body `#1`? Is a lookup table tagged as `paragraph` (or vice versa)? "
        "Is a stylized title/text tagged as `illustration` when it should be `header`?\n"
        "3. Fragmented or Merged Boxes: Are two adjacent blocks obviously fragments of the same table/paragraph (`merge`), "
        "or is a heading glued onto a table (`split`)?\n"
        "4. Garbled / Truncated / Empty OCR: Does a body block have obvious OCR garbage or empty content (`reocr`)?\n"
        "5. Missed Content: If `uncovered_ink_candidates` lists a substantial ink region (e.g. >10% ink, large area) "
        "that looks like a missed paragraph/table/header, propose `add_box` using its exact `candidate_id`.\n\n"
        "STRICT RULES:\n"
        "- If the page is coherent and accurate, set `makes_sense: true` and `proposed_fixes: []`.\n"
        "- ONLY reference exact `id` values from `blocks` and exact `candidate_id` values from `uncovered_ink_candidates`.\n"
        "- Allowed ops in `proposed_fixes`:\n"
        '  {"op":"retag","block_id":"block_1","new_role":"header","reason":"..."}\n'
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
        images_b64=None,
        temperature=0.0,
        num_ctx=8192,
        num_predict=1100,
        json_mode=True,
        think=False,
    )
    parsed = _safe_json_loads(raw) or {}
    fixes = _sanitize_proposals(parsed.get("proposed_fixes"), layout, uncovered)
    issues = [str(x).strip() for x in (parsed.get("issues") or []) if str(x).strip()][:8]
    makes_sense = bool(parsed.get("makes_sense", len(fixes) == 0 and len(issues) == 0))
    if fixes:
        makes_sense = False
    try:
        conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.85))))
    except Exception:
        conf = 0.85

    verdict = str(parsed.get("verdict") or ("Page layout and reading order look coherent." if makes_sense else "Potential layout/OCR issues detected.")).strip()
    return {
        "makes_sense": makes_sense,
        "confidence": round(conf, 2),
        "verdict": verdict,
        "issues": issues,
        "proposed_fixes": fixes,
        "uncovered_candidates": uncovered,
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
            blk = next((b for b in blocks if b["id"] == bid), None)
            if blk and new_role in VALID_ROLES:
                was_meta = blk["role"] in META_ROLES
                blk["role"] = new_role
                if was_meta and new_role not in META_ROLES:
                    blk["reading_order"] = 0 if blk["bbox"][1] < page_h * 0.25 else 9998
                normalize_orders()
                applied_log.append(f"Retagged {bid} -> {new_role}")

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
