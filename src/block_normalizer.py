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


_DASH_KV_ROW_RE = re.compile(r"^\s*([^\s—–|][^—–|]{1,38}?)\s+[—–]\s+(.+?)\s*$")
_SPACE_KV_ROW_RE = re.compile(r"^\s*([^\s—–|][^—–|]{1,38}?)\s{3,}(.+?)\s*$")
_DASH_SUB_RE = re.compile(r"^\s*[—–\-•]\s+(.+?)\s*$")


def _try_convert_dash_kv_chart(text: str) -> tuple[str, dict[str, str]] | None:
    """
    Content-agnostic em-dash / en-dash 2-column lookup chart normalizer:
      `TERRAIN`
      `Cliffs — Crumble causing landslide`
      `Marsh — Drains water off...`
    Supports optional short header line and indented dash sub-items (`— Size S — 1 in 4`).
    Returns `(formatted_markdown, structured_kv)` when >= 2 dash/aligned pairs are present.
    """
    lines = [ln.rstrip() for ln in (text or "").splitlines() if ln.strip()]
    if len(lines) < 2 or any(ln.lstrip().startswith("|") for ln in lines):
        return None

    heading = ""
    body = lines
    if (
        len(lines) >= 3
        and len(lines[0].strip()) <= 36
        and not _DASH_KV_ROW_RE.match(lines[0])
        and not _SPACE_KV_ROW_RE.match(lines[0])
        and not _DASH_SUB_RE.match(lines[0])
    ):
        heading = lines[0].strip(" *#:")
        body = lines[1:]

    entries: list[tuple[str, str, list[str]]] = []
    explicit_dash_count = 0
    matched = 0
    for ln in body:
        m_sub = _DASH_SUB_RE.match(ln)
        if m_sub and entries:
            entries[-1][2].append(m_sub.group(1).strip())
            matched += 1
            continue
        m_d = _DASH_KV_ROW_RE.match(ln)
        if m_d:
            k, v = m_d.group(1).strip(" *:"), m_d.group(2).strip()
            if len(k.split()) <= 5 and v:
                entries.append((k, v, []))
                explicit_dash_count += 1
                matched += 1
                continue
        m_s = _SPACE_KV_ROW_RE.match(ln)
        if m_s:
            k, v = m_s.group(1).strip(" *:"), m_s.group(2).strip()
            if len(k.split()) <= 5 and v:
                entries.append((k, v, []))
                matched += 1
                continue

    if len(entries) >= 2 and explicit_dash_count >= 2 and matched / float(max(1, len(body))) >= 0.75:
        md_lines: list[str] = []
        if heading:
            md_lines.append(f"**{heading}**")
        kv_dict: dict[str, str] = {}
        for k, v, subs in entries:
            md_lines.append(f"**{k}:** {v}")
            for sub in subs:
                md_lines.append(f"  - {sub}")
            full_v = f"{v} ({'; '.join(subs)})" if subs else v
            kv_dict[k] = full_v if k not in kv_dict else f"{kv_dict[k]}; {full_v}"
        return "\n".join(md_lines), kv_dict
    return None


def _try_convert_stacked_stanza_kv(text: str) -> tuple[str, dict[str, str]] | None:
    """
    Content-agnostic stacked 2-line stanza normalizer for non-pipe `table` blocks:
      `Label A`
      `Value A`
      ``
      `Label B`
      `Value B`
    Requires >= 2 blank-line-separated 2-line stanzas where line 1 is a short label (<= 36 chars,
    no terminal sentence punctuation) and line 2 is its concise value (<= 90 chars).
    """
    stanzas = [
        [ln.strip() for ln in st.splitlines() if ln.strip()]
        for st in re.split(r"\n\s*\n+", (text or "").strip())
        if st.strip()
    ]
    if len(stanzas) < 2 or not all(len(st) == 2 for st in stanzas):
        return None
    pairs: list[tuple[str, str]] = []
    for k_raw, v_raw in stanzas:
        k = k_raw.strip(" *:")
        v = v_raw.strip()
        if not (2 <= len(k) <= 36) or len(k.split()) > 5 or k.endswith((".", "!", "?")):
            return None
        if not (2 <= len(v) <= 95):
            return None
        pairs.append((k, v))
    kv_dict = {k: v for k, v in pairs}
    return _format_kv_markdown(pairs), kv_dict


_DOT_LEADER_RE = re.compile(r"(?:\s*\.{4,}\s*|\s*(?:\.\s+){3,}\.?\s*)")
_INDEX_PIPE_SEP_RE = re.compile(r"^\|\s*[-:]+\s*(?:\|\s*[-:]+\s*)*\|$")


def _try_convert_dot_leader_list(text: str) -> str | None:
    """
    Content-agnostic Back-of-Book Index & Table-of-Contents dot-leader normalizer:
    Converts raw dot-leader blocks (`Entry ............ 15; 9-13`, with indented sub-entries
    and `See also ...` lines — even when misclassified as a paragraph or 1/2-col pipe table!)
    into clean nested Markdown lists (`- Entry — 15; 9-13` / `  - Sub-entry — 11, 100`).
    """
    raw_lines = [ln.rstrip() for ln in (text or "").splitlines() if ln.strip()]
    if len(raw_lines) < 3:
        return None
    dot_hits = sum(1 for ln in raw_lines if _DOT_LEADER_RE.search(ln))
    if dot_hits < 3 and not (dot_hits >= 2 and dot_hits / float(len(raw_lines)) >= 0.50):
        return None

    out_lines: list[str] = []
    for raw in raw_lines:
        st = raw.strip()
        if _INDEX_PIPE_SEP_RE.match(st):
            continue
        # Preserve original indentation before stripping any table pipes
        lead_spaces = len(raw.replace("\t", "    ")) - len(raw.replace("\t", "    ").lstrip(" "))
        line_body = st
        if line_body.startswith("|") and line_body.endswith("|"):
            cells = [c.strip() for c in line_body.strip("|").split("|") if c.strip()]
            line_body = " — ".join(cells) if len(cells) > 1 else (cells[0] if cells else "")
            if not line_body:
                continue
        # Strip any pre-existing bullet marker so we emit uniform `- ` markers
        had_sub_bullet = False
        if re.match(r"^[-*•]\s+", line_body):
            line_body = re.sub(r"^[-*•]\s+", "", line_body).strip()
            had_sub_bullet = lead_spaces >= 2
        # Replace dot-leader run with clean ` — ` separator (or strip if trailing)
        if _DOT_LEADER_RE.search(line_body):
            parts = _DOT_LEADER_RE.split(line_body, maxsplit=1)
            lhs = parts[0].strip(" .")
            rhs = parts[1].strip() if len(parts) > 1 else ""
            line_body = f"{lhs} — {rhs}" if (lhs and rhs) else (lhs or rhs)
        if not line_body:
            continue

        # Indentation hierarchy: indented sub-entries & `See also ...` nest cleanly under parent
        is_see_also = bool(re.match(r"^(?:\*{0,2})See\s+also\b", line_body, re.I))
        if lead_spaces >= 6:
            indent = "    "
        elif lead_spaces >= 2 or had_sub_bullet or (is_see_also and out_lines):
            indent = "  "
        else:
            indent = ""
        out_lines.append(f"{indent}- {line_body}")

    return "\n".join(out_lines) if len(out_lines) >= 2 else None


def _try_convert_single_col_enum_list(text: str) -> str | None:
    """
    Demotes a non-pipe `table` that is actually a pure single-column enumeration of short
    items (e.g. `>= 4` short lines, <= 40 chars each, zero multi-space columns, no sentence prose)
    into a clean Markdown `- Item` list.
    """
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if len(lines) < 4 or any("|" in ln for ln in lines):
        return None
    if any(re.search(r"\S\s{3,}\S", ln) for ln in lines):
        return None
    if max(len(ln) for ln in lines) > 42:
        return None
    if any(ln.endswith((".", "!", "?")) and len(ln.split()) > 4 for ln in lines):
        return None
    if sum(1 for ln in lines if len(ln.split()) <= 4) / float(len(lines)) < 0.80:
        return None
    return "\n".join(f"- {ln.lstrip('-*• ').strip()}" for ln in lines)


def _try_convert_space_aligned_table(text: str) -> str | None:
    """
    Converts a pure space-aligned borderless table (e.g. `Item    Cost` or `01-40  Result`)
    into a GFM pipe table when >= 3 rows share consistent multi-space column splits
    (trying `>= 3` spaces first, then `>= 2` spaces for compact 2-space-aligned tables
    like numeric/range lookup tables).
    """
    lines = [ln.rstrip() for ln in (text or "").splitlines() if ln.strip()]
    if len(lines) < 3 or any(ln.lstrip().startswith("|") for ln in lines):
        return None

    for min_spaces in (3, 2):
        sep_re = re.compile(rf"\s{{{min_spaces},}}")
        # Optional single-line title above the rows (no multi-space split)
        title_prefix = ""
        body_lines = lines
        if not sep_re.search(lines[0].strip()) and len(lines) >= 3:
            title_prefix = lines[0].strip(" *#:")
            body_lines = lines[1:]

        if len(body_lines) < 2:
            continue

        split_rows: list[list[str]] = []
        for ln in body_lines:
            cols = [c.strip() for c in sep_re.split(ln.strip()) if c.strip()]
            if len(cols) >= 2:
                split_rows.append(cols)

        min_req = 3 if min_spaces == 3 else 2
        if len(split_rows) < min_req or len(split_rows) / float(len(body_lines)) < 0.75:
            continue
        # For compact 2-space splits, require >= 3 rows OR numeric/range index col-0 so prose never false-triggers!
        if min_spaces == 2 and len(split_rows) < 3:
            if not all(_DATA_ROW_FIRST_CELL_RE.match(r[0]) for r in split_rows):
                continue

        # Require consistent column count across majority of rows (2..6 columns)
        counts: dict[int, int] = {}
        for r in split_rows:
            counts[len(r)] = counts.get(len(r), 0) + 1
        mode_cols, mode_freq = max(counts.items(), key=lambda kv: kv[1])
        if mode_cols < 2 or mode_cols > 6 or mode_freq / float(len(split_rows)) < 0.75:
            continue

        norm_rows = [
            (r[:mode_cols] if len(r) >= mode_cols else r + [""] * (mode_cols - len(r)))
            for r in split_rows
        ]
        # If row 0 is already numeric/range data (e.g. `01-40`), preserve it as a data row
        # and synthesize a clean header using `title_prefix` (or generic column labels)!
        if _DATA_ROW_FIRST_CELL_RE.match(norm_rows[0][0]):
            if mode_cols == 2 and title_prefix:
                hdr_cells = ["#", title_prefix]
                emit_title = False
            else:
                hdr_cells = ["#"] + [f"Column {i}" for i in range(2, mode_cols + 1)]
                emit_title = bool(title_prefix)
            data_rows = norm_rows
        else:
            hdr_cells = norm_rows[0]
            data_rows = norm_rows[1:]
            emit_title = bool(title_prefix)

        hdr = "| " + " | ".join(hdr_cells) + " |"
        sep = "| " + " | ".join("---" for _ in range(mode_cols)) + " |"
        data = ["| " + " | ".join(r) + " |" for r in data_rows]
        tbl_md = "\n".join([hdr, sep] + data)
        return f"**{title_prefix}**\n\n{tbl_md}" if emit_title else tbl_md

    # Fallback for 1-space numeric-range tables (`01-50 skill level...`, `51-75 ...`, `76-90 ...`, `91-00 ...`)
    range_re = re.compile(r"^\s*(\d{1,3}\s*[-–—]\s*\d{1,3})\s+(\S.+?)\s*$")
    title_prefix = ""
    body_lines = lines
    if not range_re.match(lines[0]) and len(lines) >= 4:
        title_prefix = lines[0].strip(" *#:")
        body_lines = lines[1:]
    range_rows: list[tuple[str, str]] = []
    for ln in body_lines:
        mr = range_re.match(ln)
        if mr:
            range_rows.append((mr.group(1).strip(), mr.group(2).strip()))
    if len(range_rows) >= 3 and len(range_rows) / float(len(body_lines)) >= 0.75:
        h2 = title_prefix if title_prefix else "Result"
        hdr = f"| # | {h2} |"
        sep = "| --- | --- |"
        data = [f"| {k} | {v} |" for k, v in range_rows]
        return "\n".join([hdr, sep] + data)

    return None


def _normalize_gfm_pipe_table(text: str) -> str | None:
    """
    Purely structural, content-agnostic GFM pipe-table normalizer:
      1. Unfolds horizontal 2-up / 3-up repeated-header tables (e.g. `| A | B | A | B |` or
         `| Dice | Score | Race | Dice | Score | Race |`) vertically into ONE canonical table,
         dropping blank padding rows.
      2. Deduplicates exact repeated header rows embedded mid-table (e.g. from stacked halves).
      3. Collapses 100%-empty columns created when OCR splits a 2-line stacked column header
         (e.g. `Dice` over `Score` -> `| Dice | Score |` with a blank leading or trailing col).
    Returns normalized Markdown if any structural fix was applied, else None.
    """
    raw_lines = (text or "").splitlines()
    pipe_indices = [i for i, ln in enumerate(raw_lines) if ln.strip().startswith("|") and ln.strip().count("|") >= 2]
    if len(pipe_indices) < 3:
        return None
    # Only handle a single contiguous pipe table block cleanly
    first_i, last_i = pipe_indices[0], pipe_indices[-1]
    table_lines = [raw_lines[i].strip() for i in range(first_i, last_i + 1) if raw_lines[i].strip().startswith("|")]
    if len(table_lines) < 3:
        return None

    def _split_row(ln: str) -> list[str]:
        s = ln.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        return [c.strip() for c in s.split("|")]

    def _is_sep_row(cells: list[str]) -> bool:
        return bool(cells) and all(bool(c) and all(ch in "-:" for ch in c) for c in cells)

    hdr = _split_row(table_lines[0])
    if len(hdr) < 2 or _is_sep_row(hdr):
        return None
    n_cols = len(hdr)

    # Parse all non-separator data rows padded/trimmed to n_cols
    rows: list[list[str]] = []
    for ln in table_lines[1:]:
        cells = _split_row(ln)
        if _is_sep_row(cells):
            continue
        if len(cells) < n_cols:
            cells = cells + [""] * (n_cols - len(cells))
        elif len(cells) > n_cols:
            cells = cells[:n_cols]
        rows.append(cells)

    if len(rows) < 2:
        return None

    changed = False

    # 1. Unfold horizontal 2-up / 3-up repeated-header tables (`hdr == chunk * m`)
    hdr_low = [c.lower() for c in hdr]
    for m in (2, 3):
        if n_cols >= 2 * m and n_cols % m == 0:
            k = n_cols // m
            if k >= 2:
                chunk = hdr_low[:k]
                if any(chunk) and all(hdr_low[p * k : (p + 1) * k] == chunk for p in range(1, m)):
                    unfolded: list[list[str]] = []
                    for p in range(m):
                        for r in rows:
                            part = r[p * k : (p + 1) * k]
                            if any(c.strip() for c in part):
                                unfolded.append(part)
                    hdr = hdr[:k]
                    rows = unfolded
                    n_cols = k
                    changed = True
                    break

    # 2. Remove exact repeated header rows embedded mid-table
    hdr_norm = [c.strip().lower() for c in hdr]
    deduped = [r for r in rows if [c.strip().lower() for c in r] != hdr_norm]
    if len(deduped) != len(rows) and len(deduped) >= 2:
        rows = deduped
        changed = True

    # 3. Collapse 100%-empty columns produced by split 2-line stacked headers
    if len(rows) >= 2 and n_cols >= 3:
        # 3a. Empty non-trailing column `j` -> merge `hdr[j] + " " + hdr[j+1]` and drop col `j`
        j = 0
        while j < n_cols - 1 and n_cols >= 3:
            if all(not r[j].strip() for r in rows) and hdr[j].strip() and hdr[j + 1].strip():
                hdr[j + 1] = f"{hdr[j].strip()} {hdr[j + 1].strip()}"
                del hdr[j]
                rows = [r[:j] + r[j + 1 :] for r in rows]
                n_cols -= 1
                changed = True
                continue
            j += 1

        # 3b. Empty trailing column `n_cols - 1` caused by split 2-word left header shifting rows left by 1
        if (
            n_cols >= 3
            and all(not r[n_cols - 1].strip() for r in rows)
            and hdr[0].strip()
            and hdr[1].strip()
            and " " not in hdr[0].strip()
            and " " not in hdr[1].strip()
            and len(hdr[0].strip()) <= 12
            and len(hdr[1].strip()) <= 12
            and sum(1 for r in rows if _DATA_ROW_FIRST_CELL_RE.match(r[0].strip())) / float(len(rows)) >= 0.70
        ):
            merged_h0 = f"{hdr[0].strip()} {hdr[1].strip()}"
            hdr = [merged_h0] + hdr[2:]
            rows = [r[:-1] for r in rows]
            n_cols -= 1
            changed = True

    if not changed:
        return None

    prefix = raw_lines[:first_i]
    suffix = raw_lines[last_i + 1 :]
    rebuilt = (
        prefix
        + ["| " + " | ".join(hdr) + " |", "| " + " | ".join("---" for _ in range(n_cols)) + " |"]
        + ["| " + " | ".join(r) + " |" for r in rows]
        + suffix
    )
    return "\n".join(rebuilt).strip()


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

    # 0. Strip orphan punctuation/marker-only trailing lines (e.g. lone `\n\n*` hallucinated by VLM after a table)
    cleaned_orphan = False
    if role == "table" and "|" in content:
        raw_lines = content.splitlines()
        while raw_lines and re.match(r"^\s*[\*•\-—–]+\s*$", raw_lines[-1]):
            raw_lines.pop()
            cleaned_orphan = True
        if cleaned_orphan:
            content = "\n".join(raw_lines).rstrip()
            blk["content"] = content

        # 0b. Normalize existing GFM pipe tables (unfold 2-up repeated headers, dedupe mid-table headers, collapse empty stacked-header cols)
        norm_tbl = _normalize_gfm_pipe_table(content)
        if norm_tbl and norm_tbl != content:
            content = norm_tbl
            blk["content"] = norm_tbl
            cleaned_orphan = True

    # 0c. Back-of-Book Index / Front TOC Dot-Leader List Normalizer (strips `......` noise & preserves indent!)
    if role in ("paragraph", "table", "note_or_legend", "list"):
        dot_list = _try_convert_dot_leader_list(content)
        if dot_list and (role != "list" or dot_list != content):
            blk["role"] = "list"
            blk["content"] = dot_list
            blk.pop("structured_table", None)
            return True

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

    # 2. Non-pipe `table` blocks -> either promote space-aligned table OR demote misclassified chart/list/prose!
    if role == "table" and not any(ln.lstrip().startswith("|") for ln in content.splitlines()):
        # 2a. Em-dash / en-dash 2-column lookup chart (`Term — Value`) -> `property_list`
        dash_kv = _try_convert_dash_kv_chart(content)
        if dash_kv:
            new_md, kv_dict = dash_kv
            blk["role"] = "property_list"
            blk["content"] = new_md
            blk["structured_kv"] = kv_dict
            blk.pop("structured_table", None)
            return True

        # 2b. Try converting genuine space-aligned borderless tables to GFM pipes
        piped = _try_convert_space_aligned_table(content)
        if piped:
            blk["content"] = piped
            return True

        # 2c. Stacked 2-line `Label\nValue` stanzas mislabeled as table -> `property_list`
        stanza_kv = _try_convert_stacked_stanza_kv(content)
        if stanza_kv:
            new_md, kv_dict = stanza_kv
            blk["role"] = "property_list"
            blk["content"] = new_md
            blk["structured_kv"] = kv_dict
            blk.pop("structured_table", None)
            return True

        # 2d. Check hanging-indent numbered/lettered/dash list mislabeled as table
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        if lines and _LIST_MARKER_RE.match(lines[0]):
            blk["role"] = "list"
            blk.pop("structured_table", None)
            return True

        # 2e. Pure single-column short enumeration (`>= 4` short items) -> `list`
        enum_md = _try_convert_single_col_enum_list(content)
        if enum_md:
            blk["role"] = "list"
            blk["content"] = enum_md
            blk.pop("structured_table", None)
            return True

        # 2f. Single-paragraph prose mislabeled as table (e.g., long sentences with zero tabular structure)
        if len(lines) <= 2 and max((len(ln) for ln in lines), default=0) >= 60:
            blk["role"] = "paragraph"
            blk.pop("structured_table", None)
            return True

    return cleaned_orphan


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
