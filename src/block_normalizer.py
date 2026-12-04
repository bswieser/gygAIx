"""
Content-Agnostic Block & Page Structural Normalizer (`src/block_normalizer.py`).

Purely structural, zero-LLM, book-agnostic post-OCR normalizations that work on ANY manual
(RPG rulebooks, bestiaries, adventure modules, board games, technical manuals) without
hardcoding domain-specific field names or vocabulary:
  1. Key-Value Property Lists (`role="property_list"`):
     Detects 1-column or 2-column `Name: Value` blocks mistakenly tagged `table` (or raw text)
     and formats them cleanly as bold-key lines (`**Key:** Value`, one per line) with
     structured `structured_kv` metadata.
  2. Hanging-Indent List Demotion (`table` -> `list`):
     Reclassifies non-pipe prose blocks starting with numbered/lettered/bullet markers
     (`1.`, `A.`, `—`, `•`) that fooled geometric 2-column detectors.
  3. Space-Aligned Borderless Table Promotion:
     Converts multi-row space-aligned tabular blocks (`>= 3` spaces between columns, no colons)
     into clean GFM `| ... |` pipe tables.
  4. Detached Table-Header Re-Attachment:
     When a short multi-column header line immediately precedes a pipe table whose first row
     is already numeric data (`| 1 | ... |` or `| 01-05 | ... |`) with matching column count,
     promotes the detached header into the table's real Markdown header row.
"""

from __future__ import annotations

import re
from typing import Any

# Generic Key: Value line detector (label <= 36 chars, no pipes, colon followed by value)
_KV_SINGLE_RE = re.compile(r"^\s*(?:[-*•]\s+)?\*{0,2}([A-Za-z][A-Za-z0-9 /&'()\-]{0,34}?)\*{0,2}\s*:\s*(.+?)\s*$")
# Two side-by-side Key: Value pairs on one line separated by >= 3 spaces
_KV_SIDE_SPLIT_RE = re.compile(r"\s{3,}(?=\*{0,2}[A-Za-z][A-Za-z0-9 /&'()\-]{0,30}?\*{0,2}\s*:)")
_LIST_MARKER_RE = re.compile(r"^\s*(?:\d{1,3}[.)]|[A-Z][.)]|[ivxlcdm]+[.)]|[—–\-•\*])\s+", re.I)
_DATA_ROW_FIRST_CELL_RE = re.compile(r"^(?:\d{1,3}(?:\s*[-–—]\s*\d{1,3})?)$")


def _extract_kv_pairs(text: str) -> tuple[list[tuple[str, str]], int]:
    """
    Extracts generic `(key, value)` pairs from a non-pipe block (supporting both 1-col stacked
    and 2-col side-by-side layouts). Returns `(pairs, total_non_empty_lines)`.
    """
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines or any(ln.startswith("|") for ln in lines):
        return [], len(lines)

    pairs: list[tuple[str, str]] = []
    matched_lines = 0
    for ln in lines:
        # Split side-by-side pairs like "Level: 1    Components: V, S, M"
        segments = _KV_SIDE_SPLIT_RE.split(ln)
        seg_matched = False
        for seg in segments:
            m = _KV_SINGLE_RE.match(seg.strip())
            if m:
                k = m.group(1).strip(" *:")
                v = m.group(2).strip()
                # Reject full prose sentences that just start with "Note:" or "Example:"
                if k.lower() in ("note", "notes", "example", "examples", "explanation/description", "description") and len(v) > 85:
                    continue
                if len(k.split()) <= 5 and v:
                    pairs.append((k, v))
                    seg_matched = True
        if seg_matched:
            matched_lines += 1

    # Require at least 2 KV pairs and >= 60% of lines matching KV pattern (never misclassifies prose!)
    if len(pairs) >= 2 and matched_lines / float(max(1, len(lines))) >= 0.60:
        return pairs, len(lines)
    return [], len(lines)


def _format_kv_markdown(pairs: list[tuple[str, str]]) -> str:
    """Formats Key-Value pairs as crisp Markdown bold-name + colon + value, one per line."""
    return "\n".join(f"**{k}:** {v}" for k, v in pairs)


def _try_convert_space_aligned_table(text: str) -> str | None:
    """
    Converts a pure space-aligned borderless table (e.g. `Item    Cost`) into a GFM pipe table
    when >= 3 rows share consistent multi-space (`>= 3` spaces) column splits.
    """
    lines = [ln.rstrip() for ln in (text or "").splitlines() if ln.strip()]
    if len(lines) < 3 or any(ln.lstrip().startswith("|") for ln in lines):
        return None

    # Optional single-line title above the rows (no multi-space split)
    title_prefix = ""
    body_lines = lines
    if not re.search(r"\S\s{3,}\S", lines[0]) and len(lines) >= 4:
        title_prefix = lines[0].strip()
        body_lines = lines[1:]

    split_rows: list[list[str]] = []
    for ln in body_lines:
        cols = [c.strip() for c in re.split(r"\s{3,}", ln.strip()) if c.strip()]
        if len(cols) >= 2:
            split_rows.append(cols)

    if len(split_rows) < 3 or len(split_rows) / float(len(body_lines)) < 0.75:
        return None

    # Require consistent column count across majority of rows (2..6 columns)
    counts: dict[int, int] = {}
    for r in split_rows:
        counts[len(r)] = counts.get(len(r), 0) + 1
    mode_cols, mode_freq = max(counts.items(), key=lambda kv: kv[1])
    if mode_cols < 2 or mode_cols > 6 or mode_freq / float(len(split_rows)) < 0.75:
        return None

    norm_rows = [
        (r[:mode_cols] if len(r) >= mode_cols else r + [""] * (mode_cols - len(r)))
        for r in split_rows
    ]
    # Check if row 0 is already a header vs data; always emit valid GFM table
    hdr = "| " + " | ".join(norm_rows[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(mode_cols)) + " |"
    data = ["| " + " | ".join(r) + " |" for r in norm_rows[1:]]
    tbl_md = "\n".join([hdr, sep] + data)
    return f"**{title_prefix}**\n\n{tbl_md}" if title_prefix else tbl_md


def _try_merge_detached_table_header(prev_block: dict[str, Any], table_block: dict[str, Any]) -> bool:
    """
    Generic detached-header repair:
    If `table_block` is a pipe table whose row 0 starts with a numeric index/range (`1`, `01-05`)
    AND `prev_block` ends with a short multi-space line whose column count matches the table's
    column count, promote that line into the table's real Markdown header row!
    Mutates `prev_block` and `table_block` in place and returns True if repaired.
    """
    if table_block.get("role") != "table":
        return False
    t_lines = [ln for ln in (table_block.get("content") or "").splitlines() if ln.strip()]
    pipe_idx = [i for i, ln in enumerate(t_lines) if ln.strip().startswith("|") and "|" in ln]
    if len(pipe_idx) < 3:
        return False

    first_row_i = pipe_idx[0]
    first_cells = [c.strip() for c in t_lines[first_row_i].strip().strip("|").split("|")]
    n_cols = len(first_cells)
    if n_cols < 2 or not first_cells or not _DATA_ROW_FIRST_CELL_RE.match(first_cells[0]):
        return False

    # Inspect the last non-empty line of `prev_block`
    prev_lines = (prev_block.get("content") or "").splitlines()
    non_empty_idx = [i for i, ln in enumerate(prev_lines) if ln.strip()]
    if not non_empty_idx:
        return False
    cand_i = non_empty_idx[-1]
    cand_line = prev_lines[cand_i].strip()
    if len(cand_line) > 140 or cand_line.startswith("|"):
        return False

    hdr_cols = [c.strip(" *`") for c in re.split(r"\s{2,}", cand_line) if c.strip()]
    if len(hdr_cols) != n_cols:
        return False
    # Header cells should look like labels (contain letters, not pure digits)
    if sum(1 for c in hdr_cols if re.search(r"[A-Za-z]", c)) < max(2, n_cols - 1):
        return False

    # Rebuild the pipe table cleanly: promoted header + separator + original row 0 as data row 1!
    data_lines: list[str] = []
    for i in pipe_idx:
        ln = t_lines[i].strip()
        inner = ln.strip("|")
        if inner and all(ch in "-:| " for ch in inner):
            continue
        data_lines.append(ln)

    prefix_lines = t_lines[:first_row_i]
    suffix_lines = t_lines[pipe_idx[-1] + 1 :]
    new_hdr = "| " + " | ".join(hdr_cols) + " |"
    new_sep = "| " + " | ".join("---" for _ in range(n_cols)) + " |"
    rebuilt = prefix_lines + [new_hdr, new_sep] + data_lines + suffix_lines
    table_block["content"] = "\n".join(rebuilt).strip()

    # Remove the promoted header line from `prev_block`
    del prev_lines[cand_i]
    prev_block["content"] = "\n".join(prev_lines).strip()
    return True


def normalize_decoded_block(blk: dict[str, Any]) -> bool:
    """
    Normalizes a single decoded block in place (content-agnostic).
    Returns True if the block's role or content was upgraded.
    """
    role = blk.get("role", "paragraph")
    content = (blk.get("content") or "").strip()
    if not content or role in ("illustration", "map", "diagram", "running_header", "page_number", "noise"):
        return False

    # 1. Key-Value Property List (from misclassified `table` OR raw multi-line KV blocks)
    if role in ("table", "paragraph", "list"):
        pairs, _n_lines = _extract_kv_pairs(content)
        if pairs:
            new_md = _format_kv_markdown(pairs)
            kv_dict = {}
            for k, v in pairs:
                kv_dict[k] = v if k not in kv_dict else f"{kv_dict[k]}; {v}"
            changed = (role != "property_list") or (content != new_md) or (blk.get("structured_kv") != kv_dict)
            blk["role"] = "property_list"
            blk["content"] = new_md
            blk["structured_kv"] = kv_dict
            blk.pop("structured_table", None)
            return changed

    # 2. Non-pipe `table` blocks -> either promote space-aligned table OR demote misclassified list/prose!
    if role == "table" and not any(ln.lstrip().startswith("|") for ln in content.splitlines()):
        # 2a. Try converting genuine space-aligned borderless tables to GFM pipes
        piped = _try_convert_space_aligned_table(content)
        if piped:
            blk["content"] = piped
            return True

        # 2b. Check hanging-indent numbered/lettered/dash list mislabeled as table
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        if lines and _LIST_MARKER_RE.match(lines[0]):
            blk["role"] = "list"
            blk.pop("structured_table", None)
            return True

        # 2c. Single-paragraph prose mislabeled as table (e.g., long sentences with zero tabular structure)
        if len(lines) <= 2 and max((len(ln) for ln in lines), default=0) >= 60:
            blk["role"] = "paragraph"
            blk.pop("structured_table", None)
            return True

    return False


def normalize_decoded_page_blocks(blocks: list[dict[str, Any]]) -> int:
    """
    Runs content-agnostic block normalization + detached table-header re-attachment across a page's blocks.
    Returns count of structural improvements applied.
    """
    fixes = 0
    for blk in blocks:
        if normalize_decoded_block(blk):
            fixes += 1

    for i in range(1, len(blocks)):
        if _try_merge_detached_table_header(blocks[i - 1], blocks[i]):
            fixes += 1

    return fixes
