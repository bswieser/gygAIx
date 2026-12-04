"""
Stage 3A: Deterministic Pageless Web-Ready Manual Compositor & Citation Registry.

Reorganizes verified Stage 1 decoded pages (`decoded_p-*.json`) into a clean,
pageless multi-file Markdown manual (plus optional single-file export) using
98% deterministic cut-and-paste of verbatim text, tables, maps, and chosen artwork.

Outputs inside `workspace/<book_id>/package/`:
  - manifest.json                  (book_role, chapter hashes, verification stats, TOC)
  - citation_registry.json         (canonical gygaix:// URIs <-> MD paths#anchors <-> print pages <-> media push payloads)
  - manual/README.md               (cover art, metadata, master clickable TOC)
  - manual/chapters/00-*.md..NN.md (stitched pageless chapters with [BOOK p. N] provenance & resolved cross-refs)
  - manual/tables.md               (master table compendium deep-linked to chapters)
  - manual/glossary.md             (alphabetical glossary, anchor target for q.v. links)
  - manual/maps.md                 (pure-JSON SVG redraws + WebP originals + room keys)
  - manual/assets/                 (copied active or original .webp art + .svg map redraws)
  - manual/book_pageless.md        (optional compiled single-file manual)
  - data/tables_executable.json    (rollable structured table registry)
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from src.book_cursor import get_effective_page_blocks
from src.table_intent import classify_table_intent
from src.map_grid_extractor import render_map_spec_svg

BOOK_ROLES = (
    "core_rules",
    "adventure_module",
    "bestiary",
    "setting_supplement",
    "board_card_game",
)

_KNOWN_BOOK_HINTS: dict[str, tuple[str, str]] = {
    "dmg": ("core_rules", "Dungeon Masters Guide (AD&D 1e)"),
    "ph": ("core_rules", "Players Handbook (AD&D 1e)"),
    "phb": ("core_rules", "Players Handbook (AD&D 1e)"),
    "ua": ("core_rules", "Unearthed Arcana (AD&D 1e)"),
    "mm": ("bestiary", "Monster Manual (AD&D 1e)"),
    "mm2": ("bestiary", "Monster Manual II (AD&D 1e)"),
    "ff": ("bestiary", "Fiend Folio (AD&D 1e)"),
    "dd": ("setting_supplement", "Deities & Demigods (AD&D 1e)"),
    "ddg": ("setting_supplement", "Deities & Demigods (AD&D 1e)"),
    "kotbl": ("adventure_module", "B2: The Keep on the Borderlands"),
}


def slugify_anchor(text: str, max_len: int = 72) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    if len(s) > max_len:
        s = s[:max_len].rstrip("-")
    return s or "section"


def detect_book_role(
    book_id: str,
    book_map: Optional[dict[str, Any]] = None,
    page_docs: Optional[list[dict[str, Any]]] = None,
    override_role: Optional[str] = None,
) -> tuple[str, str]:
    """Determines `(book_role, display_title)` from explicit override, known book IDs, or title heuristics."""
    bid = (book_id or "").strip().lower()
    if bid in _KNOWN_BOOK_HINTS:
        role, title = _KNOWN_BOOK_HINTS[bid]
        return (override_role if override_role in BOOK_ROLES else role), title

    # Module code patterns (e.g., B4, S1, S3, X1, G1, T1, I6, or TSR module catalog numbers)
    display_title = re.sub(r"[_\-]+", " ", book_id).strip()
    if re.search(r"\b(?:[bsxgdti]\d+|tsr\d+[a-z]?|module|adventure)\b", bid):
        role = "adventure_module"
    elif any(k in bid for k in ("monster", "bestiary", "fiend", "creature")):
        role = "bestiary"
    elif any(k in bid for k in ("deit", "gazette", "world", "campaign", "setting", "greyhawk")):
        role = "setting_supplement"
    elif any(k in bid for k in ("board", "quest", "monopoly", "clue", "catan", "risk", "cards")):
        role = "board_card_game"
    elif any(k in bid for k in ("guide", "handbook", "manual", "rules", "dmg", "phb")):
        role = "core_rules"
    else:
        # Inspect front-page text if available
        front_txt = " ".join(
            (b.get("content") or "")
            for p in (page_docs or [])[:4]
            for b in p.get("blocks", [])
        ).lower()
        if any(k in front_txt for k in ("dungeon module", "adventure module", "wilderness adventure", "module ")):
            role = "adventure_module"
        elif "monster" in front_txt and "hit dice" in front_txt and "frequency" in front_txt:
            role = "bestiary"
        else:
            role = "core_rules"

    if override_role and override_role in BOOK_ROLES:
        role = override_role
    return role, display_title or book_id.upper()


def load_book_meta(book_root: Path, book_id: str, book_map: Optional[dict[str, Any]] = None, page_docs: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    meta_path = book_root / "book_meta.json"
    saved: dict[str, Any] = {}
    if meta_path.exists():
        try:
            saved = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            saved = {}
    role, title = detect_book_role(book_id, book_map=book_map, page_docs=page_docs, override_role=saved.get("book_role"))
    return {
        "book_id": book_id,
        "book_role": saved.get("book_role") if saved.get("book_role") in BOOK_ROLES else role,
        "display_title": saved.get("display_title") or title,
        "edition": saved.get("edition") or "AD&D 1e",
        "notes": saved.get("notes") or "",
    }


def save_book_meta(book_root: Path, meta: dict[str, Any]) -> Path:
    meta_path = book_root / "book_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta_path


# ----------------------------------------------------------------------
# Markdown Table Parsing & Multi-Page Table Continuation Merging
# ----------------------------------------------------------------------
def _split_md_table_lines(md_text: str) -> tuple[list[str], list[str], list[str]]:
    """Splits a block into (prefix_lines, table_lines, suffix_lines)."""
    lines = (md_text or "").strip().splitlines()
    t_start, t_end = -1, -1
    for i, ln in enumerate(lines):
        if "|" in ln and ln.strip().startswith("|"):
            if t_start == -1:
                t_start = i
            t_end = i
        elif t_start != -1 and ln.strip() == "":
            break
    if t_start == -1:
        return lines, [], []
    return lines[:t_start], lines[t_start : t_end + 1], lines[t_end + 1 :]


def _table_col_count(table_lines: list[str]) -> int:
    if not table_lines:
        return 0
    cells = [c.strip() for c in table_lines[0].strip().strip("|").split("|")]
    return len(cells)


def _is_separator_row(line: str) -> bool:
    s = line.strip().strip("|")
    return bool(s) and all(ch in "-:| " for ch in s)


def _normalize_header_sig(line: str) -> str:
    return re.sub(r"[^a-z0-9|]+", "", line.lower())


def can_merge_continued_tables(prev_md: str, next_md: str, next_title_hint: str = "") -> bool:
    """Checks if `next_md` is a cross-page continuation of `prev_md`."""
    _, prev_tbl, prev_suf = _split_md_table_lines(prev_md)
    next_pre, next_tbl, _ = _split_md_table_lines(next_md)
    if len(prev_tbl) < 3 or len(next_tbl) < 2:
        return False
    # Don't merge if previous table already had a trailing footnote/prose paragraph unless explicitly continued
    cont_hint = "continued" in (" ".join(next_pre) + " " + next_title_hint).lower()
    if prev_suf and not cont_hint:
        return False
    if _table_col_count(prev_tbl) != _table_col_count(next_tbl):
        return False
    if cont_hint:
        return True
    # Exact matching header row across page break
    if _normalize_header_sig(prev_tbl[0]) == _normalize_header_sig(next_tbl[0]):
        return True
    # Continuation without repeated header (first row is data, no separator row at line 1)
    if len(next_tbl) >= 2 and not _is_separator_row(next_tbl[1]) and not next_pre:
        return True
    return False


def merge_continued_tables(prev_md: str, next_md: str) -> str:
    """Merges a continued Markdown table seamlessly onto the previous table."""
    prev_pre, prev_tbl, prev_suf = _split_md_table_lines(prev_md)
    _, next_tbl, next_suf = _split_md_table_lines(next_md)
    # Strip repeated header + separator from continuation if present
    start_idx = 0
    if len(next_tbl) >= 2 and _is_separator_row(next_tbl[1]):
        start_idx = 2
    elif next_tbl and _normalize_header_sig(next_tbl[0]) == _normalize_header_sig(prev_tbl[0]):
        start_idx = 1
    merged_tbl = prev_tbl + next_tbl[start_idx:]
    parts = []
    if prev_pre:
        parts.append("\n".join(prev_pre))
    parts.append("\n".join(merged_tbl))
    if prev_suf:
        parts.append("\n".join(prev_suf))
    if next_suf:
        parts.append("\n".join(next_suf))
    return "\n\n".join(p for p in parts if p.strip())


def _extract_dice_notation(text: str) -> Optional[str]:
    m = re.search(r"\b(\d*d\d+(?:[+-]\d+)?|d%|01-100|01-00|1-100|1-20|1-12|1-10|1-8|1-6|2-12|3-18)\b", text, re.I)
    return m.group(1) if m else None


def _parse_table_rows_from_md(md_text: str) -> dict[str, Any]:
    _, tbl, _ = _split_md_table_lines(md_text)
    if len(tbl) < 3:
        return {"headers": [], "rows": []}
    headers = [c.strip() for c in tbl[0].strip().strip("|").split("|")]
    rows = []
    for ln in tbl[2:]:
        if _is_separator_row(ln):
            continue
        vals = [c.strip() for c in ln.strip().strip("|").split("|")]
        if len(vals) < len(headers):
            vals += [""] * (len(headers) - len(vals))
        rows.append(dict(zip(headers, vals[: len(headers)])))
    return {"headers": headers, "rows": rows}


# ----------------------------------------------------------------------
# Cross-Page Prose Stitching
# ----------------------------------------------------------------------
def _should_stitch_prose(prev_text: str, next_text: str, explicit_stitched: bool = False) -> bool:
    if not prev_text or not next_text:
        return False
    p = prev_text.rstrip()
    n = next_text.lstrip()
    if not p or not n:
        return False
    if p.startswith(("#", "|", "![", ">", "```", "<a ", "- ", "* ")) or n.startswith(("#", "|", "![", ">", "```", "- ", "* ")):
        return False
    if explicit_stitched:
        return True
    if p.endswith("-") and n[0].islower():
        return True
    if p[-1] not in ".!?:;\"')]" and n[0].islower():
        return True
    return False


def _join_prose(prev_text: str, next_text: str) -> str:
    p = prev_text.rstrip()
    n = next_text.lstrip()
    if p.endswith("-") and len(p) >= 2 and p[-2].isalpha() and n and n[0].islower():
        return f"{p[:-1]}{n}"
    return f"{p} {n}"


# ----------------------------------------------------------------------
# Chapter Partitioning
# ----------------------------------------------------------------------
def _resolve_active_asset(blk: dict[str, Any], art_mode: str = "active") -> Optional[str]:
    if art_mode == "original":
        return blk.get("original_asset_path") or blk.get("asset_path")
    # Default: active approved variant if selected, else asset_path
    active_id = blk.get("active_asset_id")
    if active_id and blk.get("asset_variants"):
        for v in blk["asset_variants"]:
            if v.get("id") == active_id and v.get("asset_path"):
                return v["asset_path"]
    return blk.get("asset_path")


def _extract_block_title(blk: dict[str, Any], fallback: str) -> str:
    sv = blk.get("structured_visual") or {}
    if isinstance(sv, dict) and sv.get("title"):
        return str(sv["title"]).strip()
    st = blk.get("structured_table") or {}
    if isinstance(st, dict) and st.get("title"):
        return str(st["title"]).strip()
    content = (blk.get("content") or "").strip()
    if content.startswith("!["):
        end = content.find("]")
        if end > 2:
            return content[2:end].strip()
    first_line = content.splitlines()[0].strip() if content else ""
    first_line = re.sub(r"^[#>*\s]+", "", first_line).strip(" *:")
    if first_line and not first_line.startswith("|") and len(first_line) <= 100:
        return first_line
    return fallback


def _partition_chapters(
    page_docs: list[dict[str, Any]],
    book_map: Optional[dict[str, Any]],
    total_book_pages: int,
) -> list[dict[str, Any]]:
    """
    Groups decoded pages into ordered chapter specs:
      {index, slug, title, filename, pdf_start, pdf_end, printed_start, printed_end, pages[], expected_pdf_pages[]}
    """
    by_pdf: dict[int, dict[str, Any]] = {int(p["pdf_page"]): p for p in page_docs}
    sorted_pdfs = sorted(by_pdf.keys())
    if not sorted_pdfs:
        return []

    raw_chapters = (book_map or {}).get("chapters") or []
    toc_pages = set(int(x) for x in ((book_map or {}).get("toc_pages") or []))
    glossary_pages = set(int(x) for x in ((book_map or {}).get("glossary_pages") or []))
    index_pages = set(int(x) for x in ((book_map or {}).get("index_pages") or []))

    # Build clean chapter spans when book_map has TOC chapters
    if raw_chapters:
        chapters: list[dict[str, Any]] = []
        used_pdfs: set[int] = set()

        first_ch_pdf = min(int(c.get("pdf_start") or 1) for c in raw_chapters)
        front_pdfs = [p for p in sorted_pdfs if p < first_ch_pdf and p not in toc_pages]
        if front_pdfs:
            chapters.append(
                {
                    "title": "Front Matter & Cover",
                    "pdf_start": min(front_pdfs),
                    "pdf_end": max(front_pdfs),
                    "printed_start": by_pdf[min(front_pdfs)].get("printed_page"),
                    "printed_end": by_pdf[max(front_pdfs)].get("printed_page"),
                    "expected_pdf_pages": list(range(min(front_pdfs), max(front_pdfs) + 1)),
                    "pages": [by_pdf[p] for p in front_pdfs],
                    "subsections": [],
                }
            )
            used_pdfs.update(front_pdfs)
        used_pdfs.update(toc_pages)

        # Deduplicate overlapping boundary pdf_pages cleanly: assign each pdf_page to the first chapter covering it
        for idx, ch in enumerate(raw_chapters):
            p_start = int(ch.get("pdf_start") or 1)
            p_end = int(ch.get("pdf_end") or p_start)
            if p_end < p_start:
                p_end = p_start
            # Exclude dedicated glossary/index pages from regular chapters if those have their own files
            exp_range = [p for p in range(p_start, p_end + 1) if p not in used_pdfs and p not in glossary_pages and p not in index_pages]
            if not exp_range and p_start not in used_pdfs and p_start not in glossary_pages and p_start not in index_pages:
                exp_range = [p_start]
            if not exp_range:
                # Chapter shares a single page with previous chapter (e.g. DMG p.9 Credits/Intro/The Game)
                # Keep it as a merged subsection reference or skip empty duplicate chapter
                if chapters:
                    chapters[-1].setdefault("merged_titles", []).append(ch["title"])
                    chapters[-1].setdefault("subsections", []).append(
                        {"title": ch["title"], "printed_page": ch.get("printed_start")}
                    )
                    for sub in ch.get("subsections") or []:
                        chapters[-1]["subsections"].append(sub)
                continue

            ch_pages = [by_pdf[p] for p in exp_range if p in by_pdf]
            used_pdfs.update(exp_range)
            chapters.append(
                {
                    "title": ch.get("title") or f"Chapter {idx + 1}",
                    "pdf_start": min(exp_range),
                    "pdf_end": max(exp_range),
                    "printed_start": ch.get("printed_start"),
                    "printed_end": ch.get("printed_end"),
                    "expected_pdf_pages": exp_range,
                    "pages": ch_pages,
                    "subsections": list(ch.get("subsections") or []),
                }
            )

        # Remaining decoded pages (e.g., appendices, afterword) not covered by TOC/glossary/index
        rem_pdfs = [p for p in sorted_pdfs if p not in used_pdfs and p not in glossary_pages and p not in index_pages]
        if rem_pdfs:
            chapters.append(
                {
                    "title": "Appendices & Back Matter",
                    "pdf_start": min(rem_pdfs),
                    "pdf_end": max(rem_pdfs),
                    "printed_start": by_pdf[min(rem_pdfs)].get("printed_page"),
                    "printed_end": by_pdf[max(rem_pdfs)].get("printed_page"),
                    "expected_pdf_pages": rem_pdfs,
                    "pages": [by_pdf[p] for p in rem_pdfs],
                    "subsections": [],
                }
            )

        # Finalize chapter numbering, slugs, filenames
        final_chs: list[dict[str, Any]] = []
        seen_slugs: set[str] = set()
        for i, ch in enumerate(chapters):
            base_slug = slugify_anchor(ch["title"], max_len=48)
            slug = base_slug
            suffix = 2
            while slug in seen_slugs:
                slug = f"{base_slug}-{suffix}"
                suffix += 1
            seen_slugs.add(slug)
            ch["index"] = i
            ch["slug"] = slug
            ch["filename"] = f"{i:02d}-{slug}.md"
            final_chs.append(ch)
        return final_chs

    # Fallback: No TOC chapters in book_map -> group by running header changes or 8-page sections
    groups: list[dict[str, Any]] = []
    cur_group: Optional[dict[str, Any]] = None
    for pnum in sorted_pdfs:
        if pnum in glossary_pages or pnum in index_pages:
            continue
        pdoc = by_pdf[pnum]
        rh = (pdoc.get("running_headers") or [""])[0].strip()
        # Use first header block if no running header
        if not rh:
            for b in pdoc.get("blocks", []):
                if b.get("role") == "header" and (b.get("content") or "").strip():
                    rh = _extract_block_title(b, "")
                    break
        title = rh or f"Section {(len(groups) + 1)}"
        should_split = (
            cur_group is None
            or (rh and rh.lower() != cur_group["title"].lower() and len(cur_group["pages"]) >= 2)
            or len(cur_group["pages"]) >= 10
        )
        if should_split:
            cur_group = {
                "title": title,
                "pdf_start": pnum,
                "pdf_end": pnum,
                "printed_start": pdoc.get("printed_page") or pnum,
                "printed_end": pdoc.get("printed_page") or pnum,
                "expected_pdf_pages": [pnum],
                "pages": [pdoc],
                "subsections": [],
            }
            groups.append(cur_group)
        else:
            cur_group["pages"].append(pdoc)
            cur_group["expected_pdf_pages"].append(pnum)
            cur_group["pdf_end"] = pnum
            cur_group["printed_end"] = pdoc.get("printed_page") or pnum

    seen_slugs = set()
    for i, ch in enumerate(groups):
        base_slug = slugify_anchor(ch["title"], max_len=48)
        slug = base_slug
        suffix = 2
        while slug in seen_slugs:
            slug = f"{base_slug}-{suffix}"
            suffix += 1
        seen_slugs.add(slug)
        ch["index"] = i
        ch["slug"] = slug
        ch["filename"] = f"{i:02d}-{slug}.md"
    return groups


# ----------------------------------------------------------------------
# Cross-Reference Linker (Safe: Skips Code Blocks, Links & Image URLs)
# ----------------------------------------------------------------------
def _rewrite_cross_refs(
    md_text: str,
    current_rel_path: str,
    heading_lookup: dict[str, tuple[str, str]],
    page_lookup: dict[int, tuple[str, str]],
    glossary_lookup: dict[str, str],
) -> str:
    """
    Rewrites `See <SECTION>`, `term (q.v.)`, and `p. N` into clickable relative Markdown links
    without ever corrupting existing `[...](...)` links, fenced code blocks, or headings.
    """
    lines = md_text.splitlines()
    out_lines: list[str] = []
    in_fence = False

    def rel_link(target_file: str, anchor: str) -> str:
        if target_file == current_rel_path:
            return f"#{anchor}"
        if current_rel_path.startswith("chapters/") and target_file.startswith("chapters/"):
            return f"{target_file.split('/', 1)[1]}#{anchor}"
        if current_rel_path.startswith("chapters/"):
            return f"../{target_file}#{anchor}"
        return f"{target_file}#{anchor}"

    # Protect existing markdown links and inline code spans before regex replacement
    token_pat = re.compile(r"(!?\[[^\]]*\]\([^\)]+\)|`[^`]+`|<a\b[^>]*>.*?</a>)")

    def linkify_plain_segment(seg: str) -> str:
        # 1. `See SECTION NAME`
        def repl_see(m: re.Match) -> str:
            prefix = m.group(1)
            raw_label = m.group(2)
            label = raw_label.rstrip(" .,;:")
            trail = raw_label[len(label):]
            key = re.sub(r"\s+", " ", label.lower()).strip()
            if key in heading_lookup:
                tf, anc = heading_lookup[key]
                return f"{prefix}[{label}]({rel_link(tf, anc)}){trail}"
            return m.group(0)

        seg = re.sub(r"\b(See\s+|see\s+)([A-Z][A-Z0-9 \-&',]{3,52})(?=[\.,;\)\s]|$)", repl_see, seg)

        # 2. `term (q.v.)` — match longest glossary suffix (handles "A Sage (q.v.)" AND "Hit Dice (q.v.)")
        def repl_qv(m: re.Match) -> str:
            phrase = m.group(1).strip()
            words = phrase.split()
            for start in range(len(words)):
                cand = " ".join(words[start:])
                gslug = glossary_lookup.get(cand.lower())
                if gslug:
                    lead = (" ".join(words[:start]) + " ") if start > 0 else ""
                    return f"{lead}[{cand}]({rel_link('glossary.md', gslug)}) *(q.v.)*"
            return m.group(0)

        seg = re.sub(r"\b([A-Za-z][A-Za-z \-]{1,36})\s*\(q\.v\.\)", repl_qv, seg)

        # 3. `p. 33` or `page 33`
        def repl_page(m: re.Match) -> str:
            label = m.group(0)
            pnum = int(m.group(1))
            if pnum in page_lookup:
                tf, anc = page_lookup[pnum]
                return f"[{label}]({rel_link(tf, anc)})"
            return label

        seg = re.sub(r"\b(?:p\.|page)\s*(\d{1,3})\b", repl_page, seg, flags=re.I)
        return seg

    for ln in lines:
        stripped = ln.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            out_lines.append(ln)
            continue
        if in_fence or stripped.startswith("#") or stripped.startswith("<a id="):
            out_lines.append(ln)
            continue
        parts = token_pat.split(ln)
        rebuilt = []
        for idx, part in enumerate(parts):
            if idx % 2 == 1:
                rebuilt.append(part)  # Protected link / code / anchor
            else:
                rebuilt.append(linkify_plain_segment(part))
        out_lines.append("".join(rebuilt))
    return "\n".join(out_lines)


def _compute_chapter_hash(ch_pages: list[dict[str, Any]], art_mode: str) -> str:
    h = hashlib.sha256()
    h.update(art_mode.encode("utf-8"))
    for p in ch_pages:
        h.update(json.dumps(p, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()[:16]


# ----------------------------------------------------------------------
# Main Compositor Entrypoint
# ----------------------------------------------------------------------
def compose_book_package(
    book_id: str,
    book_root: Path,
    *,
    package_dir: Optional[Path] = None,
    art_mode: str = "active",
    single_file: bool = True,
    book_role_override: Optional[str] = None,
    review_state: Optional[dict[str, Any]] = None,
    total_book_pages: Optional[int] = None,
) -> dict[str, Any]:
    """
    Deterministically composes a complete Stage 3 pageless manual package from Stage 1 decoded pages.
    Returns manifest metadata dict and writes all files under `package_dir` (default: `book_root / "package"`).
    """
    book_root = Path(book_root)
    dec_dir = book_root / "pages_decoded"
    dec_files = sorted(
        dec_dir.glob("decoded_p-*.json"),
        key=lambda p: int(re.search(r"p-(\d+)", p.name).group(1)),
    ) if dec_dir.exists() else []
    if not dec_files:
        raise ValueError(f"No decoded pages found in {dec_dir}. Decode at least one page first.")

    page_docs = [json.loads(f.read_text(encoding="utf-8")) for f in dec_files]
    map_path = book_root / "book_map.json"
    book_map = json.loads(map_path.read_text(encoding="utf-8")) if map_path.exists() else None
    glossary_path = book_root / "glossary.json"
    glossary: dict[str, str] = {}
    if glossary_path.exists():
        try:
            glossary = json.loads(glossary_path.read_text(encoding="utf-8"))
        except Exception:
            glossary = {}
    if book_map and isinstance(book_map.get("seed_glossary"), dict):
        for k, v in book_map["seed_glossary"].items():
            glossary.setdefault(k, v)

    meta = load_book_meta(book_root, book_id, book_map=book_map, page_docs=page_docs)
    if book_role_override and book_role_override in BOOK_ROLES:
        meta["book_role"] = book_role_override
        save_book_meta(book_root, meta)

    pkg_dir = Path(package_dir) if package_dir else (book_root / "package")
    manual_dir = pkg_dir / "manual"
    chapters_dir = manual_dir / "chapters"
    assets_out_dir = manual_dir / "assets"
    data_dir = pkg_dir / "data"
    for d in (manual_dir, chapters_dir, assets_out_dir, data_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Clear stale chapter markdown files before regenerating
    for old_md in chapters_dir.glob("*.md"):
        old_md.unlink()

    total_pages_est = total_book_pages or (book_map or {}).get("total_pages") or max(int(p["pdf_page"]) for p in page_docs)
    review_state = review_state or {}
    chapters = _partition_chapters(page_docs, book_map, total_pages_est)

    # Asset copier helper (deduplicated)
    copied_assets: set[str] = set()
    src_assets_dir = book_root / "assets"

    def copy_asset(rel_asset: Optional[str]) -> Optional[str]:
        if not rel_asset:
            return None
        fname = Path(rel_asset).name
        src = src_assets_dir / fname
        if not src.exists():
            # Try relative to book_root directly
            alt = book_root / rel_asset
            if alt.exists():
                src = alt
            else:
                return None
        dst = assets_out_dir / fname
        if fname not in copied_assets:
            shutil.copy2(src, dst)
            copied_assets.add(fname)
        return fname

    # Citation registry & cross-reference tables
    citation_by_uri: dict[str, dict[str, Any]] = {}
    citation_by_block: dict[str, str] = {}
    citation_by_printed_page: dict[str, str] = {}
    heading_lookup: dict[str, tuple[str, str]] = {}
    page_lookup: dict[int, tuple[str, str]] = {}
    glossary_lookup: dict[str, str] = {}

    for term in sorted(glossary.keys(), key=lambda s: s.lower()):
        gslug = slugify_anchor(term)
        glossary_lookup[term.lower()] = gslug
        uri = f"gygaix://{book_id}/glossary/{gslug}"
        citation_by_uri[uri] = {
            "uri": uri,
            "type": "glossary_term",
            "title": term,
            "manual_path": f"glossary.md#{gslug}",
            "book_id": book_id,
            "printed_pages": [],
        }

    all_tables_compendium: list[dict[str, Any]] = []
    all_maps_atlas: list[dict[str, Any]] = []
    executable_tables: list[dict[str, Any]] = []
    chapter_drafts: list[dict[str, Any]] = []
    cover_asset_fname: Optional[str] = None

    # Pass 1: Stitch each chapter deterministically and register all anchors & assets
    for ch in chapters:
        ch_rel = f"chapters/{ch['filename']}"
        ch_slug = ch["slug"]
        ch_uri = f"gygaix://{book_id}/{ch_slug}"
        ch_pages = ch["pages"]
        ch_hash = _compute_chapter_hash(ch_pages, art_mode)

        heading_lookup[ch["title"].lower()] = (ch_rel, ch_slug)
        citation_by_uri[ch_uri] = {
            "uri": ch_uri,
            "type": "chapter",
            "title": ch["title"],
            "manual_path": f"{ch_rel}#{ch_slug}",
            "book_id": book_id,
            "printed_pages": [p.get("printed_page") for p in ch_pages if p.get("printed_page")],
            "pdf_pages": [int(p["pdf_page"]) for p in ch_pages],
        }

        # Track emitted items as dicts: {kind, text, pages, meta}
        emitted: list[dict[str, Any]] = []
        seen_anchors_in_ch: set[str] = {ch_slug}

        def unique_anchor(base: str) -> str:
            s = slugify_anchor(base)
            cand = s
            n = 2
            while cand in seen_anchors_in_ch:
                cand = f"{s}-{n}"
                n += 1
            seen_anchors_in_ch.add(cand)
            return cand

        # Record missing/undecoded ranges inside this chapter
        present_pdfs = {int(p["pdf_page"]) for p in ch_pages}
        missing_pdfs = [p for p in ch["expected_pdf_pages"] if p not in present_pdfs]

        for pdoc in ch_pages:
            pdf_p = int(pdoc["pdf_page"])
            printed_p = pdoc.get("printed_page") or pdf_p
            p_anchor = f"p{printed_p}"
            if printed_p not in page_lookup:
                page_lookup[int(printed_p)] = (ch_rel, p_anchor)
                citation_by_printed_page[str(printed_p)] = f"{ch_rel}#{p_anchor}"

            emitted.append(
                {
                    "kind": "page_anchor",
                    "text": f'<a id="{p_anchor}"></a>\n<!-- source: {book_id} pdf:{pdf_p} printed:{printed_p} -->',
                    "printed_page": printed_p,
                    "pdf_page": pdf_p,
                }
            )

            # One-way pipe (`Blocks -> Canonical Page MD -> Downstream`):
            # If the user saved manual `canonical_markdown`, parse it into clean semantic blocks
            # (preserving matched artwork/map metadata & re-parsed `structured_table`s);
            # otherwise assemble directly from structured `blocks`.
            blocks = get_effective_page_blocks(pdoc)
            if not blocks and pdoc.get("polished_markdown"):
                emitted.append({"kind": "prose", "text": pdoc["polished_markdown"].strip(), "printed_page": printed_p})
                continue

            for blk in blocks:
                role = blk.get("role", "paragraph")
                if role in ("running_header", "page_number", "noise"):
                    continue
                content = (blk.get("content") or "").strip()
                if not content and role not in ("illustration", "map", "diagram"):
                    continue

                bid = blk.get("id") or f"p-{pdf_p}:blk"

                if role == "header":
                    htitle = content.lstrip("#").strip()
                    hslug = unique_anchor(htitle)
                    h_uri = f"gygaix://{book_id}/{ch_slug}/{hslug}"
                    heading_lookup.setdefault(htitle.lower(), (ch_rel, hslug))
                    citation_by_uri[h_uri] = {
                        "uri": h_uri,
                        "type": "section",
                        "title": htitle,
                        "manual_path": f"{ch_rel}#{hslug}",
                        "book_id": book_id,
                        "printed_pages": [printed_p],
                        "pdf_pages": [pdf_p],
                        "block_id": bid,
                    }
                    citation_by_block[bid] = h_uri
                    emitted.append(
                        {
                            "kind": "header",
                            "text": f'<a id="{hslug}"></a>\n## {htitle} <sub>`[{book_id.upper()} p. {printed_p}]`</sub>',
                            "printed_page": printed_p,
                        }
                    )

                elif role == "table":
                    # Check if this table continues the immediately previous non-anchor emitted table!
                    prev_tbl_item = None
                    for item in reversed(emitted):
                        if item["kind"] == "page_anchor":
                            continue
                        if item["kind"] == "table":
                            prev_tbl_item = item
                        break

                    ttitle = _extract_block_title(blk, f"Table ({book_id.upper()} p. {printed_p})")
                    if prev_tbl_item and can_merge_continued_tables(prev_tbl_item["text"], content, ttitle):
                        prev_tbl_item["text"] = merge_continued_tables(prev_tbl_item["text"], content)
                        if printed_p not in prev_tbl_item["printed_pages"]:
                            prev_tbl_item["printed_pages"].append(printed_p)
                        prev_tbl_item["block_ids"].append(bid)
                        citation_by_block[bid] = prev_tbl_item["uri"]
                        # Update compendium & executable table rows + re-classify merged table intent!
                        parsed = _parse_table_rows_from_md(prev_tbl_item["text"])
                        merged_ti = classify_table_intent(
                            prev_tbl_item["exec_entry"]["title"],
                            prev_tbl_item["text"],
                            breadcrumb=[ch["title"]],
                            headers=parsed["headers"],
                            rows=parsed["rows"],
                        )
                        prev_tbl_item["exec_entry"]["headers"] = parsed["headers"]
                        prev_tbl_item["exec_entry"]["rows"] = parsed["rows"]
                        prev_tbl_item["exec_entry"]["printed_pages"] = list(prev_tbl_item["printed_pages"])
                        prev_tbl_item["exec_entry"]["table_intent"] = merged_ti
                        prev_tbl_item["exec_entry"]["table_kind"] = merged_ti["table_kind"]
                        prev_tbl_item["exec_entry"]["when_to_use"] = merged_ti["when_to_use"]
                        if merged_ti.get("roll_spec"):
                            prev_tbl_item["exec_entry"]["roll_dice"] = merged_ti["roll_spec"]
                        prev_tbl_item["compendium_entry"]["markdown"] = prev_tbl_item["text"]
                        prev_tbl_item["compendium_entry"]["printed_pages"] = list(prev_tbl_item["printed_pages"])
                        prev_tbl_item["compendium_entry"]["table_intent"] = merged_ti
                        citation_by_uri[prev_tbl_item["uri"]]["printed_pages"] = list(prev_tbl_item["printed_pages"])
                    else:
                        tslug = unique_anchor(ttitle)
                        t_uri = f"gygaix://{book_id}/{ch_slug}/{tslug}"
                        heading_lookup.setdefault(ttitle.lower(), (ch_rel, tslug))
                        parsed = _parse_table_rows_from_md(content)
                        t_intent = classify_table_intent(
                            ttitle,
                            content,
                            breadcrumb=[ch["title"]],
                            structured_table=blk.get("structured_table"),
                            headers=parsed["headers"],
                            rows=parsed["rows"],
                        )
                        dice_expr = t_intent.get("roll_spec") or _extract_dice_notation(content)
                        exec_entry = {
                            "uri": t_uri,
                            "id": bid,
                            "book_id": book_id,
                            "title": ttitle,
                            "chapter": ch["title"],
                            "manual_path": f"{ch_rel}#{tslug}",
                            "printed_pages": [printed_p],
                            "roll_dice": dice_expr,
                            "table_kind": t_intent["table_kind"],
                            "when_to_use": t_intent["when_to_use"],
                            "table_intent": t_intent,
                            "headers": parsed["headers"],
                            "rows": parsed["rows"],
                            "structured_table": blk.get("structured_table"),
                        }
                        executable_tables.append(exec_entry)
                        comp_entry = {
                            "uri": t_uri,
                            "title": ttitle,
                            "chapter": ch["title"],
                            "chapter_link": f"{ch_rel}#{tslug}",
                            "printed_pages": [printed_p],
                            "roll_dice": dice_expr,
                            "markdown": content,
                        }
                        all_tables_compendium.append(comp_entry)
                        citation_by_uri[t_uri] = {
                            "uri": t_uri,
                            "type": "table",
                            "title": ttitle,
                            "manual_path": f"{ch_rel}#{tslug}",
                            "book_id": book_id,
                            "printed_pages": [printed_p],
                            "pdf_pages": [pdf_p],
                            "block_id": bid,
                            "roll_dice": dice_expr,
                        }
                        citation_by_block[bid] = t_uri
                        emitted.append(
                            {
                                "kind": "table",
                                "anchor": tslug,
                                "uri": t_uri,
                                "title": ttitle,
                                "text": content,
                                "printed_pages": [printed_p],
                                "block_ids": [bid],
                                "exec_entry": exec_entry,
                                "compendium_entry": comp_entry,
                            }
                        )

                elif role in ("illustration", "map", "diagram"):
                    asset_rel = _resolve_active_asset(blk, art_mode=art_mode)
                    copied_fname = copy_asset(asset_rel)
                    if pdf_p == 1 and copied_fname and not cover_asset_fname:
                        cover_asset_fname = copied_fname

                    vtitle = _extract_block_title(blk, f"{role.title()} ({book_id.upper()} p. {printed_p})")
                    vslug = unique_anchor(vtitle)
                    v_uri = f"gygaix://{book_id}/{ch_slug}/{vslug}"
                    sv = blk.get("structured_visual") or {}

                    # Rewrite relative asset links inside block content so `chapters/*.md` points to `../assets/<fname>`
                    rendered_vis = content
                    if copied_fname:
                        # Replace any assets/<old> link with ../assets/<copied_fname>
                        if re.search(r"assets/[A-Za-z0-9_\-\.]+", rendered_vis):
                            rendered_vis = re.sub(r"assets/[A-Za-z0-9_\-\.]+", f"../assets/{copied_fname}", rendered_vis)
                        else:
                            rendered_vis = f"![{vtitle}](../assets/{copied_fname})\n\n{rendered_vis}"

                    # If map has hybrid grid spec, also emit pure-JSON SVG redraw!
                    svg_fname = None
                    if role == "map" and isinstance(sv, dict) and (sv.get("grid") or sv.get("states")):
                        try:
                            svg_str = render_map_spec_svg(sv)
                            svg_fname = f"{slugify_anchor(bid)}_redraw.svg"
                            (assets_out_dir / svg_fname).write_text(svg_str, encoding="utf-8")
                            rendered_vis += f"\n\n> **Pure-Spec Map Redraw:** ![{vtitle} (SVG Redraw)](../assets/{svg_fname})"
                        except Exception:
                            svg_fname = None

                    media_payload = {
                        "asset_path": f"assets/{copied_fname}" if copied_fname else None,
                        "svg_redraw_path": f"assets/{svg_fname}" if svg_fname else None,
                        "title": vtitle,
                        "caption": sv.get("summary") or sv.get("subjects") or vtitle,
                        "diffusion_prompt": sv.get("diffusion_prompt") or None,
                    }
                    citation_by_uri[v_uri] = {
                        "uri": v_uri,
                        "type": role,
                        "title": vtitle,
                        "manual_path": f"{ch_rel}#{vslug}",
                        "book_id": book_id,
                        "printed_pages": [printed_p],
                        "pdf_pages": [pdf_p],
                        "block_id": bid,
                        "media_payload": media_payload,
                    }
                    citation_by_block[bid] = v_uri

                    if role == "map":
                        all_maps_atlas.append(
                            {
                                "uri": v_uri,
                                "title": vtitle,
                                "chapter": ch["title"],
                                "chapter_link": f"{ch_rel}#{vslug}",
                                "printed_page": printed_p,
                                "asset_fname": copied_fname,
                                "svg_fname": svg_fname,
                                "summary": sv.get("summary") or "",
                                "rooms_count": len(sv.get("states") or []),
                            }
                        )

                    emitted.append(
                        {
                            "kind": role,
                            "text": f'<a id="{vslug}"></a>\n{rendered_vis}',
                            "printed_page": printed_p,
                        }
                    )

                elif role == "caption":
                    emitted.append({"kind": "caption", "text": f"*{content}*", "printed_page": printed_p})

                elif role == "footnote":
                    emitted.append({"kind": "footnote", "text": f"> {content}", "printed_page": printed_p})

                else:
                    # Prose / list_block — stitch seamlessly across column/page boundaries!
                    prev_prose = None
                    for item in reversed(emitted):
                        if item["kind"] == "page_anchor":
                            continue
                        if item["kind"] == "prose":
                            prev_prose = item
                        break
                    if prev_prose and _should_stitch_prose(prev_prose["text"], content, explicit_stitched=bool(blk.get("stitched_from"))):
                        prev_prose["text"] = _join_prose(prev_prose["text"], content)
                    else:
                        emitted.append({"kind": "prose", "text": content, "printed_page": printed_p})

        # Render chapter body lines
        ch_lines: list[str] = [
            f'<a id="{ch_slug}"></a>',
            f"# {ch['title']}",
            "",
            f"> **Book:** {meta['display_title']} | **URI:** `{ch_uri}` | **Pages:** pp. {ch.get('printed_start') or ch['pdf_start']}–{ch.get('printed_end') or ch['pdf_end']}",
            "",
        ]
        if missing_pdfs:
            lo, hi = min(missing_pdfs), max(missing_pdfs)
            ch_lines.append(
                f"> *[Partial Ingestion: {len(ch_pages)}/{len(ch['expected_pdf_pages'])} pages decoded; pending PDF pp. {lo}–{hi}]*"
            )
            ch_lines.append("")

        for item in emitted:
            if item["kind"] == "table":
                ch_lines.append(f'<a id="{item["anchor"]}"></a>')
                ch_lines.append(item["text"])
                ch_lines.append("")
            else:
                ch_lines.append(item["text"])
                ch_lines.append("")

        verified_in_ch = sum(
            1 for p in ch_pages if (review_state.get(f"p-{int(p['pdf_page'])}") or {}).get("status") == "verified"
        )
        chapter_drafts.append(
            {
                "index": ch["index"],
                "slug": ch_slug,
                "uri": ch_uri,
                "title": ch["title"],
                "filename": ch["filename"],
                "rel_path": ch_rel,
                "pdf_start": ch["pdf_start"],
                "pdf_end": ch["pdf_end"],
                "printed_start": ch.get("printed_start"),
                "printed_end": ch.get("printed_end"),
                "decoded_pages": len(ch_pages),
                "expected_pages": len(ch["expected_pdf_pages"]),
                "verified_pages": verified_in_ch,
                "status": "verified" if (ch_pages and verified_in_ch == len(ch_pages) and not missing_pdfs) else ("complete" if not missing_pdfs and ch_pages else "partial"),
                "content_hash": ch_hash,
                "raw_markdown": "\n".join(ch_lines).strip() + "\n",
            }
        )

    # Pass 2: Resolve cross-references across all chapters now that every heading/page/glossary anchor is registered!
    for idx, chd in enumerate(chapter_drafts):
        linked_md = _rewrite_cross_refs(
            chd["raw_markdown"],
            current_rel_path=chd["rel_path"],
            heading_lookup=heading_lookup,
            page_lookup=page_lookup,
            glossary_lookup=glossary_lookup,
        )
        # Add clean Prev / TOC / Next footer navigation
        nav_parts = ["[↑ Table of Contents](../README.md)"]
        if idx > 0:
            prev_ch = chapter_drafts[idx - 1]
            nav_parts.insert(0, f"[← {prev_ch['title']}]({prev_ch['filename']})")
        if idx + 1 < len(chapter_drafts):
            next_ch = chapter_drafts[idx + 1]
            nav_parts.append(f"[{next_ch['title']} →]({next_ch['filename']})")
        linked_md += "\n---\n" + " | ".join(nav_parts) + "\n"
        (chapters_dir / chd["filename"]).write_text(linked_md, encoding="utf-8")
        chd["final_markdown"] = linked_md

    # Write manual/tables.md
    tbl_lines = [f"# {meta['display_title']} — Master Table Compendium\n", "[← Back to Table of Contents](README.md)\n"]
    if not all_tables_compendium:
        tbl_lines.append("*No structured tables decoded yet.*\n")
    else:
        for i, t in enumerate(all_tables_compendium, 1):
            pstr = ", ".join(f"p. {x}" for x in t["printed_pages"])
            dice_badge = f" · Roll: `{t['roll_dice']}`" if t.get("roll_dice") else ""
            tbl_lines.append(f"## {i}. [{t['title']}]({t['chapter_link']})")
            tbl_lines.append(f"> Chapter: **{t['chapter']}** · {pstr}{dice_badge} · URI: `{t['uri']}`\n")
            tbl_lines.append(t["markdown"])
            tbl_lines.append("\n---\n")
    (manual_dir / "tables.md").write_text("\n".join(tbl_lines), encoding="utf-8")

    # Write manual/glossary.md
    gloss_lines = [f"# {meta['display_title']} — Glossary & Abbreviations\n", "[← Back to Table of Contents](README.md)\n"]
    if not glossary:
        gloss_lines.append("*No glossary entries extracted yet.*\n")
    else:
        for term in sorted(glossary.keys(), key=lambda s: s.lower()):
            gslug = glossary_lookup[term.lower()]
            gloss_lines.append(f'<a id="{gslug}"></a>')
            gloss_lines.append(f"### {term}\n{glossary[term]}\n")
    (manual_dir / "glossary.md").write_text("\n".join(gloss_lines), encoding="utf-8")

    # Write manual/maps.md
    map_lines = [f"# {meta['display_title']} — Maps & Boards Atlas\n", "[← Back to Table of Contents](README.md)\n"]
    if not all_maps_atlas:
        map_lines.append("*No maps or game boards decoded yet.*\n")
    else:
        for m in all_maps_atlas:
            map_lines.append(f"## [{m['title']}]({m['chapter_link']}) — p. {m['printed_page']}")
            map_lines.append(f"> URI: `{m['uri']}` · Rooms/Nodes: **{m['rooms_count']}**\n")
            if m.get("summary"):
                map_lines.append(f"{m['summary']}\n")
            if m.get("svg_fname"):
                map_lines.append(f"![{m['title']} (Pure-Spec SVG Redraw)](assets/{m['svg_fname']})\n")
            if m.get("asset_fname"):
                map_lines.append(f"![{m['title']} (Original Scan)](assets/{m['asset_fname']})\n")
            map_lines.append("---\n")
    (manual_dir / "maps.md").write_text("\n".join(map_lines), encoding="utf-8")

    # Write manual/README.md (Master Pageless TOC)
    verified_total = sum(
        1 for p in page_docs if (review_state.get(f"p-{int(p['pdf_page'])}") or {}).get("status") == "verified"
    )
    readme_lines = [
        f"# {meta['display_title']}",
        "",
        f"> **Book ID:** `{book_id}` · **Role:** `{meta['book_role']}` · **Edition:** {meta['edition']} · "
        f"**Coverage:** {len(page_docs)}/{total_pages_est} pages decoded ({verified_total} verified)",
        "",
    ]
    if cover_asset_fname:
        readme_lines.append(f"![{meta['display_title']} Cover](assets/{cover_asset_fname})\n")
    readme_lines.extend(
        [
            "## Quick Reference",
            f"- [Master Table Compendium ({len(all_tables_compendium)} tables)](tables.md)",
            f"- [Glossary & Abbreviations ({len(glossary)} terms)](glossary.md)",
            f"- [Maps & Boards Atlas ({len(all_maps_atlas)} maps)](maps.md)",
            "",
            "## Chapters",
            "",
            "| # | Chapter | Pages | Decoded | Status |",
            "| ---: | :--- | :--- | ---: | :--- |",
        ]
    )
    for chd in chapter_drafts:
        ps = chd.get("printed_start") or chd["pdf_start"]
        pe = chd.get("printed_end") or chd["pdf_end"]
        badge = {"verified": "Verified", "complete": "Complete", "partial": "Partial"}.get(chd["status"], chd["status"])
        readme_lines.append(
            f"| {chd['index'] + 1} | [{chd['title']}]({chd['rel_path']}) | pp. {ps}–{pe} | {chd['decoded_pages']}/{chd['expected_pages']} | {badge} |"
        )
    readme_lines.append("")
    (manual_dir / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")

    # Optional single-file compiled pageless manual
    single_file_path: Optional[Path] = None
    if single_file:
        single_file_path = manual_dir / "book_pageless.md"
        combined = [f"# {meta['display_title']} (Pageless Complete Edition)\n"]
        for chd in chapter_drafts:
            # Adjust ../assets/ -> assets/ for root-level single file
            body = chd["raw_markdown"].replace("../assets/", "assets/")
            combined.append(body)
            combined.append("\n---\n")
        single_file_path.write_text("\n".join(combined), encoding="utf-8")

    # Write data/tables_executable.json
    (data_dir / "tables_executable.json").write_text(
        json.dumps(executable_tables, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write citation_registry.json
    registry = {
        "schema_version": "1.0",
        "book_id": book_id,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "by_uri": citation_by_uri,
        "by_block_id": citation_by_block,
        "by_printed_page": citation_by_printed_page,
    }
    (pkg_dir / "citation_registry.json").write_text(
        json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write manifest.json
    manifest = {
        "schema_version": "1.0",
        "book_id": book_id,
        "book_role": meta["book_role"],
        "display_title": meta["display_title"],
        "edition": meta["edition"],
        "art_mode": art_mode,
        "composed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stats": {
            "decoded_pages": len(page_docs),
            "total_pages": total_pages_est,
            "verified_pages": verified_total,
            "chapters": len(chapter_drafts),
            "tables": len(all_tables_compendium),
            "maps": len(all_maps_atlas),
            "glossary_terms": len(glossary),
            "assets_bundled": len(copied_assets),
            "citations": len(citation_by_uri),
        },
        "files": {
            "readme": "manual/README.md",
            "tables": "manual/tables.md",
            "glossary": "manual/glossary.md",
            "maps": "manual/maps.md",
            "single_file": "manual/book_pageless.md" if single_file_path else None,
            "citation_registry": "citation_registry.json",
            "tables_executable": "data/tables_executable.json",
        },
        "chapters": [
            {
                "index": c["index"],
                "slug": c["slug"],
                "uri": c["uri"],
                "title": c["title"],
                "rel_path": c["rel_path"],
                "pdf_start": c["pdf_start"],
                "pdf_end": c["pdf_end"],
                "printed_start": c["printed_start"],
                "printed_end": c["printed_end"],
                "decoded_pages": c["decoded_pages"],
                "expected_pages": c["expected_pages"],
                "verified_pages": c["verified_pages"],
                "status": c["status"],
                "content_hash": c["content_hash"],
            }
            for c in chapter_drafts
        ],
    }
    (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
