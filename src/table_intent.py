"""
Deterministic Zero-LLM Table Intent Classifier (`src/table_intent.py`).

Classifies every extracted RPG table into an operational archetype + executable metadata
so both `/chat` (768-d intent vector) and Engine 2 (`roll_table` / `query_table`) know:
  - `table_kind`  : `random_generator` | `matrix_lookup` | `progression_table` | `catalog_reference`
  - `roll_spec`   : exact die expression for generators (`1d100 (d%)`, `1d20`, `2d6`, `3d6`, `1d12`, `1d10`, `1d8`, `1d6`, `1d4`, ...)
  - `roll_column` : column header holding the dice roll ranges (if `random_generator`)
  - `inputs`      : lookup keys or roll trigger needed to use the table
  - `outputs`     : values produced by the table
  - `when_to_use` : concise natural-language DM trigger sentence embedded into the 768-d `Intent:` vector
"""

from __future__ import annotations

import re
from typing import Any, Optional

_DICE_HEADER_RE = re.compile(
    r"\b(dice|die|roll|score|d%|d100|1d100|d20|1d20|d12|1d12|d10|1d10|d8|1d8|d6|1d6|d4|1d4|2d6|3d6|2d4|2d10|percent|%)\b",
    re.I,
)
_EXPLICIT_DIE_RE = re.compile(
    r"\b(d%|1?d100|1?d30|1?d20|1?d12|1?d10|1?d8|1?d6|1?d4|2d6|3d6|2d4|2d10|2d8|4d6)\b",
    re.I,
)
_RANGE_CELL_RE = re.compile(r"^\s*(\d{1,3})\s*(?:[-–—]\s*(\d{1,3}))?\s*\*?\s*$")

_PROGRESSION_HINTS = (
    "level",
    "exp.",
    "experience",
    "ability score",
    "strength",
    "intelligence",
    "wisdom",
    "dexterity",
    "constitution",
    "charisma",
    "hit dice",
    "spells usable",
    "spells per day",
    "thief",
    "thieving",
    "turning undead",
    "cleric level",
    "magic-user level",
    "fighter level",
    "age",
)

_MATRIX_HINTS = (
    "matrix",
    "attack",
    "to hit",
    "saving throw",
    "armor class",
    "weapon vs",
    "time and cost",
    "discovery",
    "reaction",
    "morale",
    "modifier",
    "adjustment",
    "encounter distance",
    "visibility",
    "movement",
    "chance of",
)

_GENERATOR_TITLE_HINTS = (
    "random",
    "wandering",
    "encounter",
    "determination",
    "generation",
    "generator",
    "treasure",
    "harlot",
    "disease",
    "insanity",
    "weather",
    "mishap",
    "rumor",
    "potion miscibility",
    "reincarnation",
    "critical",
    "fumble",
)


def _parse_md_table_quick(md_text: str) -> tuple[list[str], list[list[str]]]:
    """Extracts `(headers, rows_as_lists)` from Markdown table lines."""
    lines = [ln.strip() for ln in (md_text or "").splitlines() if ln.strip().startswith("|") and "|" in ln]
    if len(lines) < 3:
        return [], []
    headers = [c.strip(" *`") for c in lines[0].strip("|").split("|")]
    rows: list[list[str]] = []
    for ln in lines[1:]:
        inner = ln.strip("|")
        if inner and all(ch in "-:| " for ch in inner):
            continue
        cells = [c.strip() for c in inner.split("|")]
        if any(cells):
            rows.append(cells)
    return headers, rows


def _extract_table_structure(
    markdown: str,
    structured_table: Optional[dict[str, Any]] = None,
    headers_override: Optional[list[str]] = None,
    rows_override: Optional[list[Any]] = None,
) -> tuple[list[str], list[list[str]]]:
    if headers_override and rows_override:
        rows_list: list[list[str]] = []
        for r in rows_override:
            if isinstance(r, dict):
                rows_list.append([str(r.get(h, "")).strip() for h in headers_override])
            elif isinstance(r, (list, tuple)):
                rows_list.append([str(x).strip() for x in r])
        return [str(h).strip() for h in headers_override], rows_list

    st = structured_table or {}
    if isinstance(st, dict) and st.get("headers") and st.get("rows"):
        hdrs = [str(h).strip() for h in st["headers"]]
        rows_l: list[list[str]] = []
        for r in st["rows"]:
            if isinstance(r, dict):
                rows_l.append([str(r.get(h, "")).strip() for h in hdrs])
            elif isinstance(r, (list, tuple)):
                rows_l.append([str(x).strip() for x in r])
        if rows_l:
            return hdrs, rows_l

    return _parse_md_table_quick(markdown)


def _normalize_die_token(tok: str) -> str:
    t = tok.lower().strip()
    if t in ("d%", "d100", "1d100"):
        return "1d100 (d%)"
    if t.startswith("d"):
        return f"1{t}"
    return t


def _infer_die_from_range_column(cells: list[str], header_hint: str, title_hint: str) -> Optional[str]:
    """
    Deterministically checks if a column consists of sequential dice roll ranges
    (`01-05..96-00`, `1..20`, `2..12`, `3..18`, etc.) and returns the exact roll spec.
    """
    parsed_spans: list[tuple[int, int]] = []
    non_empty = 0
    zero_padded_pct = False

    for raw in cells:
        s = (raw or "").strip()
        if not s:
            continue
        non_empty += 1
        m = _RANGE_CELL_RE.match(s)
        if not m:
            continue
        lo_s, hi_s = m.group(1), m.group(2)
        lo = int(lo_s)
        hi = int(hi_s) if hi_s is not None else lo
        # AD&D percentile convention: "96-00" or "00" means 100!
        if hi_s == "00" or (hi_s is None and lo_s == "00"):
            hi = 100
            if lo == 0:
                lo = 100
            zero_padded_pct = True
        if len(lo_s) == 2 and lo_s.startswith("0"):
            zero_padded_pct = True
        if lo <= hi:
            parsed_spans.append((lo, hi))

    if non_empty < 2 or len(parsed_spans) / float(non_empty) < 0.70:
        return None

    # Verify mostly ascending monotonic progression (not random prices/HP/AC numbers!)
    asc_steps = sum(
        1 for i in range(len(parsed_spans) - 1) if parsed_spans[i + 1][0] >= parsed_spans[i][0]
    )
    if len(parsed_spans) >= 3 and asc_steps / float(len(parsed_spans) - 1) < 0.70:
        return None

    min_v = min(a for a, _ in parsed_spans)
    max_v = max(b for _, b in parsed_spans)
    has_ranges = any(b > a for a, b in parsed_spans)
    header_is_dice = bool(_DICE_HEADER_RE.search(header_hint or ""))
    title_is_gen = any(k in (title_hint or "").lower() for k in _GENERATOR_TITLE_HINTS)

    # Check explicit die mentioned in column header or title first
    m_exp = _EXPLICIT_DIE_RE.search(f"{header_hint} {title_hint}")
    if m_exp and (header_is_dice or title_is_gen or has_ranges):
        return _normalize_die_token(m_exp.group(1))

    # Avoid misclassifying Ability Score (3-18) or Character Level (1-20) progression ladders as random generators
    # unless the header explicitly says Dice/Roll/Score or there are explicit roll ranges/generator title!
    h_low = (header_hint or "").lower()
    if any(k in h_low for k in ("level", "exp", "strength", "wisdom", "intelligence", "dexterity", "constitution", "charisma", "age", "hit dice")) and not header_is_dice:
        return None

    if min_v == 1 and max_v == 100:
        return "1d100 (d%)"
    if zero_padded_pct and max_v >= 90:
        return "1d100 (d%)"
    if min_v == 1 and max_v == 20 and (header_is_dice or has_ranges or title_is_gen):
        return "1d20"
    if min_v == 1 and max_v == 12 and (header_is_dice or has_ranges or title_is_gen):
        return "1d12"
    if min_v == 1 and max_v == 10 and (header_is_dice or has_ranges or title_is_gen):
        return "1d10"
    if min_v == 1 and max_v == 8 and (header_is_dice or has_ranges or title_is_gen):
        return "1d8"
    if min_v == 1 and max_v == 6 and (header_is_dice or has_ranges or title_is_gen):
        return "1d6"
    if min_v == 1 and max_v == 4 and (header_is_dice or has_ranges or title_is_gen):
        return "1d4"
    if min_v == 2 and max_v == 12 and (header_is_dice or has_ranges or title_is_gen):
        return "2d6"
    if min_v == 3 and max_v == 18 and (header_is_dice or title_is_gen):
        return "3d6"
    if min_v == 2 and max_v == 8 and (header_is_dice or has_ranges or title_is_gen):
        return "2d4"
    if min_v == 2 and max_v == 20 and (header_is_dice or has_ranges or title_is_gen):
        return "2d10"
    if min_v == 1 and max_v == 30 and (header_is_dice or has_ranges or title_is_gen):
        return "1d30"

    if header_is_dice and max_v > min_v:
        return f"{min_v}-{max_v}"
    return None


def classify_table_intent(
    title: str,
    markdown: str,
    *,
    breadcrumb: Optional[list[str]] = None,
    structured_table: Optional[dict[str, Any]] = None,
    headers: Optional[list[str]] = None,
    rows: Optional[list[Any]] = None,
) -> dict[str, Any]:
    """
    Deterministically infers operational table intent (`table_kind`, `roll_spec`, `roll_column`,
    `inputs`, `outputs`, `when_to_use`) with 0 LLM calls.
    """
    hdrs, row_lists = _extract_table_structure(
        markdown,
        structured_table=structured_table,
        headers_override=headers,
        rows_override=rows,
    )
    clean_title = (title or "Table").strip()
    ctx = " > ".join(b for b in (breadcrumb or []) if b) or clean_title
    combined_low = f"{clean_title} {ctx} {' '.join(hdrs)}".lower()

    # 1. Check Column 0 (and Column 1 if Col 0 is empty/category) for random dice-range generator
    roll_spec: Optional[str] = None
    roll_col_idx: Optional[int] = None
    roll_col_name: Optional[str] = None

    if hdrs and row_lists:
        for ci in range(min(2, len(hdrs))):
            col_cells = [r[ci] if ci < len(r) else "" for r in row_lists]
            die = _infer_die_from_range_column(col_cells, hdrs[ci], clean_title)
            if die:
                roll_spec = die
                roll_col_idx = ci
                roll_col_name = hdrs[ci] or f"Column {ci + 1}"
                break

    # Fallback: title explicitly names a random generator + an explicit die appears in title/notes
    if not roll_spec and any(k in combined_low for k in _GENERATOR_TITLE_HINTS):
        m_die = _EXPLICIT_DIE_RE.search(f"{clean_title} {' '.join(hdrs)} {(markdown or '')[:400]}")
        if m_die:
            roll_spec = _normalize_die_token(m_die.group(1))
            roll_col_idx = 0 if hdrs else None
            roll_col_name = hdrs[0] if hdrs else "Die Roll"

    col0 = hdrs[0] if hdrs else "Entry"
    other_cols = [h for i, h in enumerate(hdrs) if i != (roll_col_idx if roll_col_idx is not None else 0) and h]
    outputs_str = ", ".join(other_cols[:5]) if other_cols else "result values"

    # 2. Classify table_kind
    if roll_spec:
        table_kind = "random_generator"
        inputs = [f"roll {roll_spec}"]
        outputs = other_cols[:6] or ["generated_result"]
        when_to_use = (
            f"Random generator (roll {roll_spec}): use '{clean_title}' ({ctx}) "
            f"when rolling {roll_spec} on '{roll_col_name}' to generate {outputs_str}."
        )
    elif any(k in (col0.lower() + " " + clean_title.lower()) for k in _PROGRESSION_HINTS):
        table_kind = "progression_table"
        inputs = [col0]
        outputs = other_cols[:6] or ["progression_values"]
        when_to_use = (
            f"Progression table: look up '{clean_title}' ({ctx}) by {col0} "
            f"to determine {outputs_str}."
        )
    elif any(k in combined_low for k in _MATRIX_HINTS) or (len(hdrs) >= 4 and any(re.search(r"^-?\d+$", h) for h in hdrs[1:])):
        table_kind = "matrix_lookup"
        inputs = [col0] + (other_cols[:4] if other_cols else ["column_key"])
        outputs = ["matrix_cell_value"]
        col_preview = " / ".join(other_cols[:5]) if other_cols else "columns"
        when_to_use = (
            f"Matrix lookup table: cross-reference '{clean_title}' ({ctx}) by {col0} x [{col_preview}] "
            f"to resolve exact mechanical values."
        )
    else:
        table_kind = "catalog_reference"
        inputs = [col0]
        outputs = other_cols[:6] or ["entry_details"]
        when_to_use = (
            f"Reference catalog: look up '{clean_title}' ({ctx}) by {col0} "
            f"for {outputs_str}."
        )

    return {
        "table_kind": table_kind,
        "roll_spec": roll_spec,
        "roll_column": roll_col_name,
        "inputs": inputs,
        "outputs": outputs,
        "when_to_use": when_to_use,
        "row_count": len(row_lists),
        "col_count": len(hdrs),
    }
