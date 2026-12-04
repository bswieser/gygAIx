"""
Stage 1/3 Autonomous QA & Self-Healing Agents (P3 + P4):
  - Agent 1: Deterministic Gatekeeper (`audit_page_deterministic`) — ~5ms/page zero-LLM defect detector
  - Agent 2: Autonomous Self-Healer (`heal_page_autonomous`) — bounded, reversible mechanical & VLM repair loop
  - Agent 4: Cross-Page Continuity & Book Watchdog (`audit_book_continuity`) — chapter/book seam checker

Hard Safety Guarantees:
  1. Never mutates human-`verified` or `human_edited` pages.
  2. Writes a pre-heal undo snapshot (`qa_backups/<pid>_preheal.json`) before any edit.
  3. Bounded max 2 repair passes per page before escalating to Agent 3 (Rationalizer) / Human Triage.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from src.book_cursor import DivideAndConquerDecoder, resolve_printed_page_from_anchors
from src.ifttt_rules import evaluate_ifttt_rules
from src.rationalizer import detect_uncovered_ink_regions
from src.table_strategies import FlowCrossingOrderStrategy

_INFRA_NOTE_PAT = re.compile(
    r"(?:HTTPConnectionPool|Max retries exceeded|Read timed out|ConnectTimeout|Connection refused|actively refused|503 Service Unavailable|502 Bad Gateway)",
    re.I,
)
_PLACEHOLDER_PAT = re.compile(
    r"\[(?:TABLE PENDING OCR|PROSE PENDING|DECODE ERROR|OCR FAILED|EMPTY)",
    re.I,
)


def is_infra_flag_note(note: str) -> bool:
    return bool(note and _INFRA_NOTE_PAT.search(note))


def clear_infra_false_flags(review_state: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Removes false `flagged` statuses created by LAN Ollama outages/timeouts."""
    cleaned = copy.deepcopy(review_state)
    cleared_pids: list[str] = []
    for pid, entry in list(cleaned.items()):
        if isinstance(entry, dict) and entry.get("status") == "flagged" and is_infra_flag_note(entry.get("note") or ""):
            del cleaned[pid]
            cleared_pids.append(pid)
    cleared_pids.sort(key=lambda s: int(s.split("-")[-1]) if s.split("-")[-1].isdigit() else 0)
    return cleaned, cleared_pids


# ======================================================================
# Agent 1: Deterministic Gatekeeper (Zero-LLM, ~5ms/page)
# ======================================================================
def _looks_like_prose_not_table(text: str) -> bool:
    """True when a block tagged `table` has zero pipes and clearly contains normal English prose."""
    t = (text or "").strip()
    if "|" in t or _PLACEHOLDER_PAT.search(t) or len(t) < 35:
        return False
    # Never misclassify a truncated/mashed HTML table (containing `<` or repeated em-dash table cells `——`) as prose!
    if "<" in t or "——" in t or t.count("—") >= 4:
        return False
    words = re.findall(r"[A-Za-z]{2,}", t)
    if len(words) < 7:
        return False
    # Prose has sentence punctuation or normal lowercase words rather than pure tabular numbers
    has_lower_words = sum(1 for w in words if any(c.islower() for c in w)) >= 5
    has_sent_punct = any(ch in t for ch in (".", ",", ";", ":"))
    return has_lower_words and has_sent_punct


def audit_page_deterministic(
    page_doc: dict[str, Any],
    layout: Optional[dict[str, Any]] = None,
    *,
    book_root: Optional[Path] = None,
    book_map: Optional[dict[str, Any]] = None,
    check_uncovered_ink: bool = False,
) -> dict[str, Any]:
    """
    Agent 1 (Deterministic Gatekeeper): inspects a decoded page in milliseconds with zero LLM calls.
    Returns `{page_id, pdf_page, passed, auto_verifiable, score, issues[]}`.
    """
    pid = page_doc.get("page_id") or f"p-{page_doc.get('pdf_page', 0)}"
    pnum = int(page_doc.get("pdf_page") or 0)
    issues: list[dict[str, Any]] = []
    blocks = page_doc.get("blocks") or []
    running_headers = [str(h).strip() for h in (page_doc.get("running_headers") or []) if str(h).strip()]

    # 1. Printed page monotonicity / anchor check
    if book_map and book_map.get("page_anchors") and pnum > 0:
        est = resolve_printed_page_from_anchors(pnum, book_map)
        actual_p = page_doc.get("printed_page")
        if est is not None and actual_p is not None and isinstance(actual_p, int) and abs(actual_p - est) > 3:
            issues.append(
                {
                    "code": "printed_page_drift",
                    "severity": "medium",
                    "block_id": None,
                    "auto_fix": "sync_printed_page",
                    "expected_printed_page": est,
                    "detail": f"printed_page={actual_p} disagrees with book_map anchor ({est}).",
                }
            )

    # 2. Per-block deterministic integrity checks
    for blk in blocks:
        bid = blk.get("id") or ""
        short_id = bid.split(":")[-1]
        role = blk.get("role") or "paragraph"
        content = (blk.get("content") or "").strip()

        if not content:
            if role not in ("illustration", "map", "diagram"):
                issues.append(
                    {
                        "code": "empty_block_content",
                        "severity": "medium",
                        "block_id": short_id,
                        "auto_fix": "prune_empty_block",
                        "detail": f"Empty {role} block ({short_id}).",
                    }
                )
            continue

        if _PLACEHOLDER_PAT.search(content):
            issues.append(
                {
                    "code": "dry_run_placeholder",
                    "severity": "high",
                    "block_id": short_id,
                    "auto_fix": "reocr_block",
                    "detail": f"Placeholder/error content in {short_id}: {content[:60]}",
                }
            )
            continue

        if re.search(r"(\b\w{4,}\b)(?:\s+\1){4,}", content, re.I):
            issues.append(
                {
                    "code": "ocr_repetition_loop",
                    "severity": "high",
                    "block_id": short_id,
                    "auto_fix": "reocr_block",
                    "detail": f"Repeated token loop detected in {short_id}.",
                }
            )

        if re.search(r"[\u4e00-\u9fff\u0400-\u04ff]", content):
            issues.append(
                {
                    "code": "foreign_script_hallucination",
                    "severity": "high",
                    "block_id": short_id,
                    "auto_fix": "reocr_block",
                    "detail": f"Non-Latin script hallucination detected in {short_id}.",
                }
            )

        if role == "table":
            if "|" not in content:
                if _looks_like_prose_not_table(content):
                    issues.append(
                        {
                            "code": "prose_tagged_as_table",
                            "severity": "medium",
                            "block_id": short_id,
                            "auto_fix": "retag_paragraph",
                            "detail": f"Block {short_id} tagged `table` has zero pipes and reads as prose.",
                        }
                    )
                else:
                    issues.append(
                        {
                            "code": "table_missing_pipes",
                            "severity": "high",
                            "block_id": short_id,
                            "auto_fix": "reocr_block",
                            "detail": f"Table block {short_id} has no Markdown `|` columns.",
                        }
                    )
            else:
                tlines = [ln.strip() for ln in content.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|")]
                col_counts = [len(ln.strip("|").split("|")) for ln in tlines]
                if col_counts and (max(col_counts) - min(col_counts) >= 2):
                    issues.append(
                        {
                            "code": "table_ragged_columns",
                            "severity": "medium",
                            "block_id": short_id,
                            "auto_fix": "reocr_block",
                            "detail": f"Table {short_id} has ragged column counts ({min(col_counts)}..{max(col_counts)}).",
                        }
                    )
                # Detect unencoded multi-row grouped headers (trailing empty cells OR long repeated `Group: Sub` prefixes / `Col N` tail)
                if len(tlines) >= 4:
                    hdr_cells = [c.strip() for c in tlines[0].strip("|").split("|")]
                    non_empty_h = [i for i, c in enumerate(hdr_cells) if c]
                    trailing_empty_h = [i for i, c in enumerate(hdr_cells) if not c and any(j < i for j in non_empty_h)]
                    long_prefixed = [c.split(": ", 1)[0].strip() for c in hdr_cells if ": " in c and len(c.split(": ", 1)[0].strip()) > 14]
                    has_repeated_long_prefix = any(long_prefixed.count(p) >= 2 for p in set(long_prefixed))
                    has_dummy_col = any(re.match(r"^Col\s+\d+$", c, re.I) for c in hdr_cells)
                    if trailing_empty_h or has_repeated_long_prefix or has_dummy_col:
                        issues.append(
                            {
                                "code": "unencoded_multi_row_table_header",
                                "severity": "medium",
                                "block_id": short_id,
                                "auto_fix": "normalize_table_headers",
                                "detail": f"Table {short_id} has unencoded spanning/prefixed header row.",
                            }
                        )

        if role in ("illustration", "map"):
            ap = blk.get("asset_path")
            missing_file = bool(book_root and ap and not (book_root / ap).exists())
            if not ap or missing_file:
                issues.append(
                    {
                        "code": "visual_missing_asset",
                        "severity": "high",
                        "block_id": short_id,
                        "auto_fix": "reocr_block",
                        "detail": f"Visual block {short_id} ({role}) is missing its cropped image asset.",
                    }
                )
            elif role == "illustration":
                sv = blk.get("structured_visual") or {}
                has_dp = "Diffusion Prompt:" in content or bool(sv.get("diffusion_prompt"))
                if (not has_dp) or len(content) < 400:
                    issues.append(
                        {
                            "code": "legacy_truncated_artwork",
                            "severity": "medium",
                            "block_id": short_id,
                            "auto_fix": "reocr_block",
                            "detail": f"Illustration {short_id} still uses legacy/truncated description ({len(content)}c).",
                        }
                    )

        if role == "paragraph" and running_headers:
            rh0 = running_headers[0]
            # Only flag as a duplicate running header if the block sits near the top margin (<14% height);
            # NEVER strip authentic mid-page chapter titles (e.g. `APPENDIX B` at y=294 on DMG p-174!).
            page_h = int((layout or {}).get("page_metadata", {}).get("source_height") or 1000)
            blk_y1 = (blk.get("bbox") or [0, 0, 0, 0])[1]
            if len(rh0) >= 6 and blk_y1 < page_h * 0.14:
                first_line = content.splitlines()[0].strip("*# ").strip()
                if first_line.lower() == rh0.lower() and len(content.splitlines()) >= 2:
                    issues.append(
                        {
                            "code": "running_header_duplicated_in_body",
                            "severity": "low",
                            "block_id": short_id,
                            "auto_fix": "strip_dup_header",
                            "header_text": rh0,
                            "detail": f"Body paragraph {short_id} repeats page running header '{rh0}'.",
                        }
                    )

        # 2a. Zero-HTML Leak Check (no raw <table>/<tr>/<td>/<th>/<sub>/<sup>/<br> allowed in Markdown!)
        if re.search(r"</?(?:table|tr|td|th|thead|tbody|sub|sup|br|div|span)\b", content, re.I):
            issues.append(
                {
                    "code": "raw_html_leak",
                    "severity": "high",
                    "block_id": short_id,
                    "auto_fix": "compile_html_to_markdown",
                    "detail": f"Block {short_id} ({role}) contains raw HTML tags instead of clean Markdown.",
                }
            )

        # 2b. Oversized monster paragraph box swallowing multi-column/art content (e.g. p-173:block_9, p-174:block_38)
        if layout and role not in ("illustration", "map", "table", "running_header", "page_number", "noise"):
            pm = layout.get("page_metadata") or {}
            sw = int(pm.get("source_width") or 800)
            sh = int(pm.get("source_height") or 1000)
            bb = blk.get("bbox") or [0, 0, 0, 0]
            bw, bh = bb[2] - bb[0], bb[3] - bb[1]
            if bw > sw * 0.72 and bh > sh * 0.30:
                issues.append(
                    {
                        "code": "oversized_mixed_block",
                        "severity": "high",
                        "block_id": short_id,
                        "auto_fix": "escalate_rationalizer",
                        "detail": f"Block {short_id} ({role}) spans {int(bw*100/sw)}%W x {int(bh*100/sh)}%H (likely swallows columns/art).",
                    }
                )

        # 2c. Un-tagged dice table sitting inside a `paragraph` (e.g. p-173:block_6, block_7)
        if role == "paragraph" and content:
            dice_rows = len(re.findall(r"(?m)^\s*(?:\d{1,2}\s*[-–]\s*\d{1,2}|\d{1,2})\s{2,}\S", content))
            if dice_rows >= 3 or (re.search(r"\bTABLE\s+[IVX0-9]+", content) and re.search(r"\bDie\b", content)):
                issues.append(
                    {
                        "code": "untagged_dice_table",
                        "severity": "medium",
                        "block_id": short_id,
                        "auto_fix": "escalate_rationalizer",
                        "detail": f"Paragraph {short_id} appears to be an untagged dice table ({dice_rows} dice rows).",
                    }
                )

    # 3. Geometric Flow-Crossing Reading Order Audit (catches p-172 & p-174 zigzags / backward jumps!)
    if layout and layout.get("blocks"):
        pm = layout.get("page_metadata") or {}
        sw = int(pm.get("source_width") or 800)
        sh = int(pm.get("source_height") or 1000)
        flow = FlowCrossingOrderStrategy.audit_reading_order(layout["blocks"], sw, sh)
        if not flow["is_clean"] and flow.get("order_differs"):
            issues.append(
                {
                    "code": "scrambled_reading_order",
                    "severity": "high" if (flow["backward_col_jumps"] or flow["column_zigzags"] >= 2) else "medium",
                    "block_id": None,
                    "auto_fix": "escalate_rationalizer",
                    "flow_energy": flow["energy"],
                    "detail": (
                        f"Scrambled reading order (energy={flow['energy']}: "
                        f"{len(flow['backward_col_jumps'])} backward jumps, "
                        f"{flow['column_zigzags']} L/R zigzags, {flow['segment_crossings']} crossings)."
                    ),
                }
            )

    # 3b. Flag weird illustration-overlaps-text/table geometry so humans spot-check diagonal/wrap-around art!
    if layout and layout.get("blocks"):
        l_blks = layout["blocks"]
        art_blks = [b for b in l_blks if b.get("role") == "illustration" and b.get("bbox")]
        txt_blks = [b for b in l_blks if b.get("role") in ("header", "table", "paragraph", "list", "note_or_legend") and b.get("bbox")]
        for ab in art_blks:
            ax1, ay1, ax2, ay2 = ab["bbox"]
            ov_ids = []
            for tb in txt_blks:
                tx1, ty1, tx2, ty2 = tb["bbox"]
                ix1, iy1 = max(ax1, tx1), max(ay1, ty1)
                ix2, iy2 = min(ax2, tx2), min(ay2, ty2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    t_area = max(1, (tx2 - tx1) * (ty2 - ty1))
                    if inter / float(t_area) >= 0.15:
                        ov_ids.append(tb["id"])
            if ov_ids:
                issues.append(
                    {
                        "code": "art_overlaps_text_or_table",
                        "severity": "medium",
                        "block_id": ab["id"],
                        "auto_fix": None,
                        "detail": f"Illustration {ab['id']} overlaps {', '.join(ov_ids[:4])} — human spot-check recommended.",
                    }
                )

    # 4. Optional OpenCV uncovered-ink detector (reuses Rationalizer's geometry check!)
    if check_uncovered_ink and layout:
        try:
            src_path = Path(layout.get("page_metadata", {}).get("source_path") or "")
            if src_path.exists():
                with Image.open(src_path) as wimg:
                    uncovered = detect_uncovered_ink_regions(wimg, layout)
                pm = layout.get("page_metadata") or {}
                page_area = float(max(1, int(pm.get("source_width") or 800) * int(pm.get("source_height") or 1000)))
                for reg in uncovered:
                    area_ratio = (reg.get("width", 0) * reg.get("height", 0)) / page_area
                    if area_ratio >= 0.012:
                        issues.append(
                            {
                                "code": "uncovered_ink_region",
                                "severity": "medium",
                                "block_id": None,
                                "auto_fix": "add_uncovered_box",
                                "bbox": reg["bbox"],
                                "detail": f"Uncovered ink region detected ({area_ratio*100:.1f}% of page area).",
                            }
                        )
        except Exception:
            pass

    n_high = sum(1 for i in issues if i["severity"] == "high")
    n_med = sum(1 for i in issues if i["severity"] == "medium")
    n_low = sum(1 for i in issues if i["severity"] == "low")
    score = max(0, 100 - 25 * n_high - 12 * n_med - 4 * n_low)

    return {
        "page_id": pid,
        "pdf_page": pnum,
        "passed": (n_high == 0 and n_med == 0),
        "auto_verifiable": len(issues) == 0,
        "score": score,
        "counts": {"high": n_high, "medium": n_med, "low": n_low},
        "issues": issues,
    }


# ======================================================================
# Agent 2: Autonomous Self-Healer (Bounded, Reversible, Safe)
# ======================================================================
def _build_safe_block_hints(book_id: str, page_doc: dict[str, Any], pnum: int) -> dict[str, Any]:
    rh = page_doc.get("running_headers") or []
    return {
        "breadcrumb_str": " > ".join(rh) if rh else f"{book_id.upper()} p.{page_doc.get('printed_page') or pnum}",
        "prev_tail": "",
        "expected_topics": "",
        "next_page_topics": "",
        "glossary_hints": [],
    }


def heal_page_autonomous(
    book_id: str,
    book_root: Path,
    pnum: int,
    *,
    review_entry: Optional[dict[str, Any]] = None,
    book_map: Optional[dict[str, Any]] = None,
    decoder: Optional[DivideAndConquerDecoder] = None,
    allow_vlm: bool = False,
    check_uncovered_ink: bool = False,
    max_attempts: int = 2,
    ifttt_rules: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """
    Agent 2 (Autonomous Self-Healer):
      - Respects human locks (`verified` or `human_edited` -> never mutated!).
      - Saves pre-heal undo snapshot to `qa_backups/<pid>_preheal.json`.
      - Applies safe mechanical zero-LLM repairs first, then targeted single-block VLM repairs if `allow_vlm=True`.
      - Re-audits with Agent 1; returns updated status recommendation (`auto_verified` vs `flagged`).
    """
    book_root = Path(book_root)
    pid = f"p-{pnum}"
    dpath = book_root / "pages_decoded" / f"decoded_{pid}.json"
    lpath = book_root / "layouts" / f"layout_{pid}.json"
    if not dpath.exists():
        return {"page_id": pid, "skipped": True, "reason": "not_decoded"}

    page_doc = json.loads(dpath.read_text(encoding="utf-8"))
    layout = json.loads(lpath.read_text(encoding="utf-8")) if lpath.exists() else None

    # Hard human-protection guard (protects verified pages, edited OCR, AND manually edited layouts!)
    human_edited_layout = bool((layout or {}).get("page_metadata", {}).get("human_edited_layout"))
    if (review_entry or {}).get("status") == "verified" or page_doc.get("human_edited") or human_edited_layout:
        audit = audit_page_deterministic(page_doc, layout, book_root=book_root, book_map=book_map, check_uncovered_ink=False)
        return {
            "page_id": pid,
            "skipped": True,
            "reason": "human_protected",
            "audit_before": audit,
            "audit_after": audit,
            "actions_taken": [],
            "recommended_status": (review_entry or {}).get("status") or "verified",
        }

    audit_before = audit_page_deterministic(
        page_doc, layout, book_root=book_root, book_map=book_map, check_uncovered_ink=check_uncovered_ink
    )
    ifttt_auto_hits: list[dict[str, Any]] = []
    ifttt_propose_hits: list[dict[str, Any]] = []
    if ifttt_rules and layout:
        ifttt_auto_hits = evaluate_ifttt_rules(layout, page_doc, ifttt_rules, book_id=book_id, modes=("auto_apply",))
        ifttt_propose_hits = evaluate_ifttt_rules(layout, page_doc, ifttt_rules, book_id=book_id, modes=("propose",))

    if audit_before["auto_verifiable"] and not ifttt_auto_hits and not ifttt_propose_hits:
        return {
            "page_id": pid,
            "skipped": False,
            "healed": False,
            "audit_before": audit_before,
            "audit_after": audit_before,
            "actions_taken": [],
            "recommended_status": "auto_verified",
        }

    # Backup original state before touching anything!
    backup_dir = book_root / "qa_backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / f"{pid}_preheal.json"
    if not backup_path.exists():
        backup_path.write_text(
            json.dumps({"page_doc": page_doc, "layout": layout}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    actions_taken: list[str] = []
    layout_changed = False
    doc_changed = False
    cur_audit = audit_before

    # Pass 0: Content-agnostic block structural normalizer (Key:Value property_list,
    # hanging-indent list demotion, space-aligned tables, detached table-header merge).
    from src.block_normalizer import normalize_decoded_page_blocks
    norm_fixes = normalize_decoded_page_blocks(page_doc.get("blocks") or [])
    if norm_fixes:
        doc_changed = True
        actions_taken.append(f"normalized {norm_fixes} structural block(s) (property_list/list/table)")

    # Apply human-approved `auto_apply` IFTTT rules first!
    for ih in ifttt_auto_hits:
        op = ih.get("op")
        sid = ih.get("block_id")
        if op == "retag" and sid and ih.get("new_role"):
            new_role = ih["new_role"]
            for b in page_doc.get("blocks", []):
                if b["id"].split(":")[-1] == sid and b.get("role") != new_role:
                    b["role"] = new_role
                    b["needs_reocr"] = True
                    doc_changed = True
            if layout:
                for lb in layout.get("blocks", []):
                    if lb["id"] == sid and lb.get("role") != new_role:
                        lb["role"] = new_role
                        layout_changed = True
            actions_taken.append(ih["summary"])
        elif op == "delete" and sid:
            page_doc["blocks"] = [b for b in page_doc.get("blocks", []) if b["id"].split(":")[-1] != sid]
            if layout:
                layout["blocks"] = [lb for lb in layout.get("blocks", []) if lb["id"] != sid]
                layout_changed = True
            doc_changed = True
            actions_taken.append(ih["summary"])
        elif op == "reocr" and sid:
            for b in page_doc.get("blocks", []):
                if b["id"].split(":")[-1] == sid:
                    b["needs_reocr"] = True
                    doc_changed = True
            actions_taken.append(ih["summary"])

    if doc_changed or layout_changed:
        cur_audit = audit_page_deterministic(
            page_doc, layout, book_root=book_root, book_map=book_map, check_uncovered_ink=check_uncovered_ink
        )

    for _attempt in range(max(1, min(2, max_attempts))):
        if cur_audit["auto_verifiable"]:
            break
        progress = False

        # Pass A: Zero-LLM Mechanical Repairs
        for iss in list(cur_audit["issues"]):
            fix = iss.get("auto_fix")
            sid = iss.get("block_id")

            if fix == "retag_paragraph" and sid:
                for b in page_doc.get("blocks", []):
                    if b["id"].split(":")[-1] == sid and b.get("role") == "table":
                        b["role"] = "paragraph"
                        b.pop("structured_table", None)
                        doc_changed = True
                        progress = True
                        actions_taken.append(f"retagged {sid} table->paragraph (0 VLM cost)")
                if layout:
                    for lb in layout.get("blocks", []):
                        if lb["id"] == sid and lb.get("role") == "table":
                            lb["role"] = "paragraph"
                            layout_changed = True

            elif fix == "strip_dup_header" and sid:
                hdr_txt = (iss.get("header_text") or "").lower()
                for b in page_doc.get("blocks", []):
                    if b["id"].split(":")[-1] == sid:
                        lines = (b.get("content") or "").splitlines()
                        if len(lines) >= 2 and lines[0].strip("*# ").strip().lower() == hdr_txt:
                            b["content"] = "\n".join(lines[1:]).lstrip()
                            doc_changed = True
                            progress = True
                            actions_taken.append(f"stripped duplicate running header from {sid}")

            elif fix == "prune_empty_block" and sid:
                orig_n = len(page_doc.get("blocks", []))
                page_doc["blocks"] = [b for b in page_doc.get("blocks", []) if b["id"].split(":")[-1] != sid]
                if len(page_doc["blocks"]) < orig_n:
                    doc_changed = True
                    progress = True
                    actions_taken.append(f"pruned empty block {sid}")
                if layout:
                    orig_ln = len(layout.get("blocks", []))
                    layout["blocks"] = [lb for lb in layout.get("blocks", []) if lb["id"] != sid]
                    if len(layout["blocks"]) < orig_ln:
                        layout_changed = True

            elif fix == "compile_html_to_markdown" and sid:
                for b in page_doc.get("blocks", []):
                    if b["id"].split(":")[-1] == sid:
                        old_c = b.get("content") or ""
                        new_c = DivideAndConquerDecoder._clean_ocr_response(old_c)
                        if new_c != old_c:
                            b["content"] = new_c
                            if b.get("role") == "table" and "|" in new_c:
                                _, st = DivideAndConquerDecoder._merge_markdown_table_slices([new_c])
                                b["structured_table"] = st
                            doc_changed = True
                            progress = True
                            actions_taken.append(f"compiled raw HTML -> clean Markdown on {sid} (0 VLM cost)")

            elif fix == "normalize_table_headers" and sid:
                for b in page_doc.get("blocks", []):
                    if b["id"].split(":")[-1] == sid and b.get("role") == "table":
                        old_c = b.get("content") or ""
                        new_c, st = DivideAndConquerDecoder._merge_markdown_table_slices([old_c])
                        if new_c != old_c and st.get("headers"):
                            b["content"] = new_c
                            b["structured_table"] = st
                            doc_changed = True
                            progress = True
                            actions_taken.append(
                                f"encoded grouped table headers on {sid} ({st.get('header_strategy')}, 0 VLM cost)"
                            )

            elif fix == "sync_printed_page" and iss.get("expected_printed_page") is not None:
                page_doc["printed_page"] = int(iss["expected_printed_page"])
                doc_changed = True
                progress = True
                actions_taken.append(f"synced printed_page->{iss['expected_printed_page']}")

        # Pass B: Targeted VLM Repairs (only when caller permits and decoder is online!)
        if allow_vlm and decoder is not None and decoder.online and layout:
            hi_path = Path(layout.get("page_metadata", {}).get("highres_path") or "")
            if hi_path.exists():
                reocr_ids = [
                    iss["block_id"]
                    for iss in cur_audit["issues"]
                    if iss.get("auto_fix") == "reocr_block" and iss.get("block_id")
                ]
                if reocr_ids:
                    hints = _build_safe_block_hints(book_id, page_doc, pnum)
                    with Image.open(hi_path) as hi_img:
                        for sid in dict.fromkeys(reocr_ids):
                            lb = next((x for x in layout.get("blocks", []) if x["id"] == sid), None)
                            if not lb:
                                continue
                            dec = decoder.decode_block(hi_img, lb, hints, book_root / "assets", pid)
                            eff_role = (
                                dec.get("visual_type")
                                if (lb["role"] == "illustration" and dec.get("visual_type") in ("diagram", "map"))
                                else lb["role"]
                            )
                            for i, b in enumerate(page_doc.get("blocks", [])):
                                if b["id"].split(":")[-1] == sid:
                                    page_doc["blocks"][i] = {
                                        **b,
                                        **dec,
                                        "role": eff_role,
                                        "needs_reocr": False,
                                    }
                                    doc_changed = True
                                    progress = True
                                    actions_taken.append(f"re-decoded {sid} ({eff_role})")
                                    break

        if not progress:
            break

        # Clear stale polished markdown if we changed underlying blocks
        if doc_changed:
            page_doc.pop("polished_markdown", None)
            page_doc.pop("polish_stats", None)

        cur_audit = audit_page_deterministic(
            page_doc, layout, book_root=book_root, book_map=book_map, check_uncovered_ink=check_uncovered_ink
        )

    if doc_changed:
        tmp_d = dpath.with_suffix(".json.tmp")
        tmp_d.write_text(json.dumps(page_doc, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_d.replace(dpath)
    if layout_changed and layout is not None:
        tmp_l = lpath.with_suffix(".json.tmp")
        tmp_l.write_text(json.dumps(layout, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_l.replace(lpath)

    rec_status = "auto_verified" if (cur_audit["passed"] and not ifttt_propose_hits) else "flagged"
    return {
        "page_id": pid,
        "skipped": False,
        "healed": bool(actions_taken),
        "backup_path": str(backup_path) if actions_taken else None,
        "audit_before": audit_before,
        "audit_after": cur_audit,
        "actions_taken": actions_taken,
        "ifttt_proposals": ifttt_propose_hits,
        "recommended_status": rec_status,
    }


# ======================================================================
# Agent 4: Cross-Page Continuity & Book Watchdog
# ======================================================================
def audit_book_continuity(
    book_id: str,
    book_root: Path,
    review_state: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Agent 4 (Cross-Page Continuity & Book Watchdog):
    Audits book-wide seams across page boundaries, stale layout_dirty pages,
    false outage flags, and missing TOC pages. Zero LLM cost (~50ms for a whole book).
    """
    book_root = Path(book_root)
    dec_dir = book_root / "pages_decoded"
    map_path = book_root / "book_map.json"
    book_map = json.loads(map_path.read_text(encoding="utf-8")) if map_path.exists() else None
    review_state = review_state or {}

    dec_files = sorted(
        dec_dir.glob("decoded_p-*.json"),
        key=lambda p: int(re.search(r"p-(\d+)", p.name).group(1)),
    ) if dec_dir.exists() else []
    page_docs = [json.loads(f.read_text(encoding="utf-8")) for f in dec_files]
    by_pdf = {int(p["pdf_page"]): p for p in page_docs}

    stale_dirty: list[str] = []
    continuity_warnings: list[dict[str, Any]] = []
    infra_flags: list[str] = []
    status_breakdown = {"verified": 0, "auto_verified": 0, "flagged": 0, "unreviewed": 0}

    for pid, entry in review_state.items():
        if isinstance(entry, dict) and entry.get("status") == "flagged" and is_infra_flag_note(entry.get("note") or ""):
            infra_flags.append(pid)

    for pdoc in page_docs:
        pid = pdoc["page_id"]
        st = (review_state.get(pid) or {}).get("status", "unreviewed")
        status_breakdown[st] = status_breakdown.get(st, 0) + 1
        if pdoc.get("layout_dirty"):
            stale_dirty.append(pid)

    # Check cross-page prose & table seams on consecutive decoded pages
    sorted_pdfs = sorted(by_pdf.keys())
    for i in range(len(sorted_pdfs) - 1):
        p1, p2 = sorted_pdfs[i], sorted_pdfs[i + 1]
        if p2 != p1 + 1:
            continue
        b1 = [b for b in (by_pdf[p1].get("blocks") or []) if (b.get("content") or "").strip()]
        b2 = [b for b in (by_pdf[p2].get("blocks") or []) if (b.get("content") or "").strip()]
        if not b1 or not b2:
            continue
        last_b, first_b = b1[-1], b2[0]
        # Seam check 1: Last paragraph on p1 ends mid-sentence, yet first block on p2 is NOT a lowercase continuation
        if last_b.get("role") == "paragraph":
            txt1 = (last_b.get("content") or "").rstrip()
            txt2 = (first_b.get("content") or "").lstrip()
            if txt1 and txt2 and txt1[-1] not in ".!?:;\"')]" and not txt1.endswith((".", "!", "?", ":")):
                if first_b.get("role") == "header" or (first_b.get("role") == "paragraph" and txt2[0].isupper() and not txt1.endswith("-")):
                    continuity_warnings.append(
                        {
                            "type": "possible_broken_sentence_seam",
                            "from_page": f"p-{p1}",
                            "to_page": f"p-{p2}",
                            "tail": txt1[-70:],
                            "next_head": txt2[:70],
                        }
                    )

    # Check missing chapter pages against book_map.json
    missing_chapters: list[dict[str, Any]] = []
    if book_map and book_map.get("chapters"):
        for ch in book_map["chapters"]:
            s = int(ch.get("pdf_start") or 1)
            e = int(ch.get("pdf_end") or s)
            miss = [p for p in range(s, e + 1) if p not in by_pdf]
            if miss:
                missing_chapters.append(
                    {
                        "chapter": ch.get("title"),
                        "missing_count": len(miss),
                        "range": f"p-{min(miss)}..p-{max(miss)}",
                    }
                )

    return {
        "book_id": book_id,
        "decoded_pages": len(page_docs),
        "status_breakdown": status_breakdown,
        "infra_false_flags_count": len(infra_flags),
        "infra_false_flags": sorted(infra_flags, key=lambda s: int(s.split("-")[-1]) if s.split("-")[-1].isdigit() else 0),
        "stale_layout_dirty_pages": stale_dirty,
        "continuity_warnings_count": len(continuity_warnings),
        "continuity_warnings": continuity_warnings[:30],
        "incomplete_chapters_count": len(missing_chapters),
        "incomplete_chapters": missing_chapters[:20],
    }
