"""
Stage 3B: Book-Role-Aware Hierarchical Map-Reduce Summarizer & AI DM Library Catalog.

Builds a 3-tier hash-cached Knowledge Pyramid on top of Stage 3A's composed manual:
  - Level 1 (MAP):    Section / Subsection Cards (`summaries/sections/*.json`)
  - Level 2 (REDUCE): Chapter / Dungeon-Level Dossiers (`summaries/chapters/*.json/.md`)
  - Level 3 (ROOT):   Book Executive Brain Card (`summaries/book_brief.json/.md`, ~1,500 tokens)
  - Level 4 (LIB):    Cross-Book AI DM Bookshelf (`knowledge/library_catalog.json`)

Supports tailored extraction profiles by `book_role`:
  - `core_rules`, `adventure_module`, `bestiary`, `setting_supplement`, `board_card_game`

All LLM passes use `think=False` JSON mode on LAN Ollama (`gemma4:latest`), with an
optional `extractive_fallback=True` deterministic mode for offline/fast structural briefs.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from src.book_compositor import BOOK_ROLES, compose_book_package, load_book_meta, slugify_anchor
from src.book_cursor import OllamaClient

DEFAULT_LAN_OLLAMA_URL = "http://192.168.0.9:11434"

ROLE_FOCUS_INSTRUCTIONS: dict[str, str] = {
    "core_rules": (
        "Focus on actionable tabletop RPG rules: core_mechanics (concrete rules/formulas), "
        "edge_cases (exceptions/modifiers), key_tables (exact table names), entities (classes/spells/items/monsters), "
        "and when_to_consult (when an AI DM should pull this section during play)."
    ),
    "adventure_module": (
        "Focus on running this adventure module as an AI Dungeon Master: plot_hooks_and_premise, "
        "locations_and_levels (numbered areas/dungeon levels), factions_and_npcs (motivations/alliances), "
        "monsters_and_encounters, traps_and_secrets, key_treasures, and when_to_consult."
    ),
    "bestiary": (
        "Focus on monster reference indexing: creatures (names + HD/AC/special traits if present), "
        "habitats_and_ecology, special_attacks_and_defenses, and when_to_consult."
    ),
    "setting_supplement": (
        "Focus on campaign lore & worldbuilding: lore_and_pantheons, regions_and_factions, "
        "notable_figures_and_artifacts, and when_to_consult."
    ),
    "board_card_game": (
        "Focus on game engine rules: setup_and_components, turn_sequence, victory_conditions, "
        "special_rules_and_cards, and when_to_consult."
    ),
}


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _safe_json_parse(raw: str) -> Optional[dict[str, Any]]:
    if not raw:
        return None
    s = re.sub(r"<think>.*?</think>", "", raw, flags=re.S | re.I).strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", s, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def _split_chapter_into_sections(chapter_md: str, chapter_meta: dict[str, Any], max_section_chars: int = 7500) -> list[dict[str, Any]]:
    """
    Splits a composed chapter Markdown file cleanly along `<a id="...">` / `## ` section boundaries
    into digest-sized sections for Level 1 MAP summarization.
    """
    lines = chapter_md.splitlines()
    raw_sections: list[dict[str, Any]] = []
    cur_title = chapter_meta["title"]
    cur_anchor = chapter_meta["slug"]
    cur_lines: list[str] = []

    pending_anchor: Optional[str] = None
    for ln in lines:
        m_anc = re.match(r'^<a id="([^"]+)"></a>$', ln.strip())
        if m_anc:
            pending_anchor = m_anc.group(1)
            cur_lines.append(ln)
            continue
        m_h2 = re.match(r"^##\s+(.+?)(?:\s*<sub>.*</sub>)?\s*$", ln.strip())
        if m_h2:
            if cur_lines and any(x.strip() and not x.strip().startswith(("<!--", "<a ", "> **Book:")) for x in cur_lines):
                raw_sections.append(
                    {"title": cur_title, "anchor": cur_anchor, "text": "\n".join(cur_lines).strip()}
                )
                cur_lines = [ln]
            else:
                # Preserve leading `<!-- source: ... -->` page markers right before the first heading!
                leading_markers = [x for x in cur_lines if x.strip().startswith("<!--")]
                cur_lines = leading_markers + [ln]
            cur_title = m_h2.group(1).strip()
            cur_anchor = pending_anchor or slugify_anchor(cur_title)
            pending_anchor = None
            continue
        cur_lines.append(ln)

    if cur_lines and any(x.strip() for x in cur_lines):
        raw_sections.append({"title": cur_title, "anchor": cur_anchor, "text": "\n".join(cur_lines).strip()})

    if not raw_sections:
        raw_sections = [{"title": chapter_meta["title"], "anchor": chapter_meta["slug"], "text": chapter_md.strip()}]

    # Coalesce tiny adjacent sections (< 5200 chars) and cap giant sections cleanly so Map stays fast
    merged: list[dict[str, Any]] = []
    for sec in raw_sections:
        if merged and len(merged[-1]["text"]) + len(sec["text"]) < 5200:
            merged[-1]["text"] += "\n\n" + sec["text"]
            if sec["title"] not in merged[-1].setdefault("sub_headings", []):
                merged[-1]["sub_headings"].append(sec["title"])
        else:
            sec["sub_headings"] = [sec["title"]]
            merged.append(sec)

    def _extract_pages_with_carry(
        chunk_txt: str,
        last_printed: Optional[int],
        last_pdf: Optional[int],
    ) -> tuple[list[int], list[int], Optional[int], Optional[int]]:
        pr_found = [int(x) for x in re.findall(r"printed:(\d+)", chunk_txt)]
        # Also catch inline heading citation badges like <sub>`[DMG p. 33]`</sub>
        pr_found.extend(int(x) for x in re.findall(r"<sub>`\[[A-Za-z0-9_-]+\s+p\.\s*(\d+)\]`</sub>", chunk_txt))
        pdf_found = [int(x) for x in re.findall(r"pdf:(\d+)", chunk_txt)]

        if pr_found:
            cur_last_pr = pr_found[-1]
            # If the chunk starts with prose before its first page break, it also spans the previous page!
            first_marker = re.search(r"(?:printed:\d+|<sub>`\[[A-Za-z0-9_-]+\s+p\.\s*\d+\]`</sub>)", chunk_txt)
            if last_printed is not None and first_marker and first_marker.start() > 120:
                pr_found.insert(0, last_printed)
            pr_pages = sorted(set(pr_found))
        elif last_printed is not None:
            pr_pages = [last_printed]
            cur_last_pr = last_printed
        else:
            pr_pages = sorted(set(chapter_meta.get("printed_pages") or []))[:1]
            cur_last_pr = pr_pages[-1] if pr_pages else None

        if pdf_found:
            cur_last_pdf = pdf_found[-1]
            first_pdf = re.search(r"pdf:\d+", chunk_txt)
            if last_pdf is not None and first_pdf and first_pdf.start() > 120:
                pdf_found.insert(0, last_pdf)
            pdf_pages = sorted(set(pdf_found))
        elif last_pdf is not None:
            pdf_pages = [last_pdf]
            cur_last_pdf = last_pdf
        else:
            pdf_pages = []
            cur_last_pdf = None

        return pr_pages, pdf_pages, cur_last_pr, cur_last_pdf

    final_sections: list[dict[str, Any]] = []
    carry_printed: Optional[int] = (chapter_meta.get("printed_pages") or [None])[0]
    carry_pdf: Optional[int] = None

    for idx, sec in enumerate(merged):
        txt = sec["text"]
        if len(txt) <= max_section_chars:
            sec_pages, sec_pdf_pages, carry_printed, carry_pdf = _extract_pages_with_carry(txt, carry_printed, carry_pdf)
            final_sections.append(
                {
                    "index": len(final_sections),
                    "slug": slugify_anchor(f"{chapter_meta['slug']}-{sec['anchor']}" if sec["anchor"] != chapter_meta["slug"] else f"{chapter_meta['slug']}-part-{idx + 1}", max_len=64),
                    "anchor": sec["anchor"],
                    "title": sec["title"],
                    "sub_headings": sec.get("sub_headings") or [sec["title"]],
                    "printed_pages": sec_pages,
                    "pdf_pages": sec_pdf_pages,
                    "text": txt,
                    "content_hash": _sha16(txt),
                }
            )
        else:
            # Chunk oversized section on paragraph boundaries
            paras = txt.split("\n\n")
            buf: list[str] = []
            part_i = 1
            for para in paras:
                if buf and sum(len(x) for x in buf) + len(para) > max_section_chars:
                    chunk_txt = "\n\n".join(buf)
                    sec_pages, sec_pdf_pages, carry_printed, carry_pdf = _extract_pages_with_carry(chunk_txt, carry_printed, carry_pdf)
                    final_sections.append(
                        {
                            "index": len(final_sections),
                            "slug": slugify_anchor(f"{chapter_meta['slug']}-{sec['anchor']}-p{part_i}", max_len=64),
                            "anchor": sec["anchor"],
                            "title": f"{sec['title']} (Part {part_i})",
                            "sub_headings": sec.get("sub_headings") or [sec["title"]],
                            "printed_pages": sec_pages,
                            "pdf_pages": sec_pdf_pages,
                            "text": chunk_txt,
                            "content_hash": _sha16(chunk_txt),
                        }
                    )
                    buf = [para]
                    part_i += 1
                else:
                    buf.append(para)
            if buf:
                chunk_txt = "\n\n".join(buf)
                sec_pages, sec_pdf_pages, carry_printed, carry_pdf = _extract_pages_with_carry(chunk_txt, carry_printed, carry_pdf)
                final_sections.append(
                    {
                        "index": len(final_sections),
                        "slug": slugify_anchor(f"{chapter_meta['slug']}-{sec['anchor']}-p{part_i}", max_len=64),
                        "anchor": sec["anchor"],
                        "title": f"{sec['title']} (Part {part_i})" if part_i > 1 else sec["title"],
                        "sub_headings": sec.get("sub_headings") or [sec["title"]],
                        "printed_pages": sec_pages,
                        "pdf_pages": sec_pdf_pages,
                        "text": chunk_txt,
                        "content_hash": _sha16(chunk_txt),
                    }
                )
    return final_sections


def _extractive_section_card(sec: dict[str, Any], chapter_meta: dict[str, Any], book_id: str, book_role: str) -> dict[str, Any]:
    """Deterministic zero-LLM extractive Level 1 Section Card fallback."""
    txt = sec["text"]
    # Extract clean prose sentences (skip markdown markup, HTML anchors, tables, images)
    plain_lines = [
        ln.strip()
        for ln in txt.splitlines()
        if ln.strip()
        and not ln.strip().startswith(("#", "|", "![", "<a ", "<!--", "> **Book:", "> *[Partial", "---"))
    ]
    joined = re.sub(r"\s+", " ", " ".join(plain_lines))
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", joined) if len(s.strip()) >= 25]
    tldr = sentences[:4] or [f"Covers {', '.join(sec.get('sub_headings') or [sec['title']])}."]
    tables_found = sorted(set(re.findall(r"([A-Z][A-Za-z0-9 &'\-]{3,55}TABLE(?:\s+[IVX0-9]+)?)", txt)))[:8]
    bold_terms = sorted(set(re.findall(r"\*\*([A-Za-z][A-Za-z0-9 /\-']{2,35}):?\*\*", txt)))[:12]
    media_assets = sorted(set(re.findall(r"\.\./assets/([A-Za-z0-9_\-\.]+)", txt)))[:8]
    return {
        "level": 1,
        "id": f"{book_id}:sec_summary:{sec['slug']}",
        "book_id": book_id,
        "book_role": book_role,
        "chapter_slug": chapter_meta["slug"],
        "chapter_title": chapter_meta["title"],
        "section_slug": sec["slug"],
        "title": sec["title"],
        "manual_path": f"{chapter_meta['rel_path']}#{sec['anchor']}",
        "uri": f"gygaix://{book_id}/{chapter_meta['slug']}/{sec['anchor']}",
        "printed_pages": sec["printed_pages"],
        "content_hash": sec["content_hash"],
        "summarizer_mode": "extractive",
        "tldr": tldr,
        "key_points": bold_terms[:8] or sec.get("sub_headings", [])[:6],
        "key_tables": tables_found,
        "entities": bold_terms[:10],
        "media_assets": [f"assets/{m}" for m in media_assets],
        "when_to_consult": f"Consult when referencing {sec['title']} in {chapter_meta['title']}.",
    }


def _llm_section_card(
    sec: dict[str, Any],
    chapter_meta: dict[str, Any],
    book_id: str,
    book_role: str,
    client: OllamaClient,
    model: str,
) -> dict[str, Any]:
    role_focus = ROLE_FOCUS_INSTRUCTIONS.get(book_role, ROLE_FOCUS_INSTRUCTIONS["core_rules"])
    prompt = (
        f"You are indexing a tabletop RPG book ({book_id.upper()}, book_role={book_role}) for an AI Dungeon Master.\n"
        f"Chapter: {chapter_meta['title']} | Section: {sec['title']}\n"
        f"{role_focus}\n\n"
        "Return STRICT JSON ONLY with keys:\n"
        '{\n'
        '  "tldr": ["3 to 5 concise factual bullets — never invent rules or numbers not in the text"],\n'
        '  "key_points": ["concrete mechanics, factions, locations, traps, or rules exceptions"],\n'
        '  "key_tables": ["exact table or chart names appearing in this section"],\n'
        '  "entities": ["notable spells, monsters, NPCs, classes, items, or places"],\n'
        '  "when_to_consult": "1 sentence describing when an AI DM should drill into this section"\n'
        '}\n\n'
        "SECTION TEXT:\n"
        f"{sec['text'][:7500]}"
    )
    raw = client.chat(model, prompt, temperature=0.1, num_ctx=8192, num_predict=900, json_mode=True, think=False)
    parsed = _safe_json_parse(raw)
    if not parsed or not parsed.get("tldr"):
        return _extractive_section_card(sec, chapter_meta, book_id, book_role)

    media_assets = sorted(set(re.findall(r"\.\./assets/([A-Za-z0-9_\-\.]+)", sec["text"])))[:8]
    return {
        "level": 1,
        "id": f"{book_id}:sec_summary:{sec['slug']}",
        "book_id": book_id,
        "book_role": book_role,
        "chapter_slug": chapter_meta["slug"],
        "chapter_title": chapter_meta["title"],
        "section_slug": sec["slug"],
        "title": sec["title"],
        "manual_path": f"{chapter_meta['rel_path']}#{sec['anchor']}",
        "uri": f"gygaix://{book_id}/{chapter_meta['slug']}/{sec['anchor']}",
        "printed_pages": sec["printed_pages"],
        "content_hash": sec["content_hash"],
        "summarizer_mode": f"llm:{model}",
        "tldr": [str(x).strip() for x in (parsed.get("tldr") or []) if str(x).strip()][:6],
        "key_points": [str(x).strip() for x in (parsed.get("key_points") or []) if str(x).strip()][:12],
        "key_tables": [str(x).strip() for x in (parsed.get("key_tables") or []) if str(x).strip()][:10],
        "entities": [str(x).strip() for x in (parsed.get("entities") or []) if str(x).strip()][:14],
        "media_assets": [f"assets/{m}" for m in media_assets],
        "when_to_consult": str(parsed.get("when_to_consult") or f"Consult for {sec['title']}.").strip(),
    }


def _reduce_chapter_dossier(
    chapter_meta: dict[str, Any],
    sec_cards: list[dict[str, Any]],
    book_id: str,
    book_role: str,
    client: Optional[OllamaClient],
    model: str,
) -> dict[str, Any]:
    combined_hash = _sha16(json.dumps([c["content_hash"] for c in sec_cards]) + book_role)
    all_tables = sorted({t for c in sec_cards for t in (c.get("key_tables") or [])})[:16]
    all_entities = sorted({e for c in sec_cards for e in (c.get("entities") or [])})[:24]
    all_pages = sorted({p for c in sec_cards for p in (c.get("printed_pages") or [])})
    section_ids = [c["id"] for c in sec_cards]

    overview = ""
    highlights: list[str] = []
    when_to_consult = ""
    mode = "extractive"

    if client is not None and sec_cards:
        condensed = []
        for c in sec_cards:
            condensed.append(
                f"### {c['title']} ({c['manual_path']})\n"
                f"- TLDR: {'; '.join(c.get('tldr') or [])}\n"
                f"- Key: {', '.join((c.get('key_points') or [])[:6])}\n"
                f"- Tables: {', '.join((c.get('key_tables') or [])[:5])}"
            )
        prompt = (
            f"You are creating a Level 2 Chapter Dossier for {book_id.upper()} (book_role={book_role}).\n"
            f"Chapter: {chapter_meta['title']}\n"
            f"{ROLE_FOCUS_INSTRUCTIONS.get(book_role, '')}\n\n"
            "Synthesize these Level 1 section briefs into STRICT JSON ONLY:\n"
            '{\n'
            '  "overview": "2-4 sentence executive overview of the entire chapter",\n'
            '  "highlights": ["4 to 8 key subsystems, rules, factions, or dungeon areas covered"],\n'
            '  "when_to_consult": "1-2 sentences telling an AI DM when to drill into this chapter"\n'
            '}\n\n'
            "SECTION BRIEFS:\n" + "\n\n".join(condensed)[:9000]
        )
        raw = client.chat(model, prompt, temperature=0.1, num_ctx=8192, num_predict=800, json_mode=True, think=False)
        parsed = _safe_json_parse(raw)
        if parsed and parsed.get("overview"):
            overview = str(parsed["overview"]).strip()
            highlights = [str(x).strip() for x in (parsed.get("highlights") or []) if str(x).strip()][:10]
            when_to_consult = str(parsed.get("when_to_consult") or "").strip()
            mode = f"llm:{model}"

    if not overview:
        bullets = [b for c in sec_cards for b in (c.get("tldr") or [])[:1]][:5]
        overview = " ".join(bullets) or f"Chapter covering {chapter_meta['title']}."
        highlights = [c["title"] for c in sec_cards[:8]]
        when_to_consult = f"Consult {chapter_meta['title']} ({chapter_meta['rel_path']}) for {', '.join(highlights[:4])}."

    return {
        "level": 2,
        "id": f"{book_id}:ch_summary:{chapter_meta['slug']}",
        "book_id": book_id,
        "book_role": book_role,
        "chapter_slug": chapter_meta["slug"],
        "title": chapter_meta["title"],
        "manual_path": f"{chapter_meta['rel_path']}#{chapter_meta['slug']}",
        "uri": chapter_meta["uri"],
        "printed_pages": all_pages,
        "status": chapter_meta.get("status", "partial"),
        "content_hash": combined_hash,
        "summarizer_mode": mode,
        "overview": overview,
        "highlights": highlights,
        "key_tables": all_tables,
        "entities": all_entities,
        "when_to_consult": when_to_consult,
        "section_ids": section_ids,
    }


def _reduce_book_brief(
    manifest: dict[str, Any],
    chapter_dossiers: list[dict[str, Any]],
    client: Optional[OllamaClient],
    model: str,
) -> dict[str, Any]:
    book_id = manifest["book_id"]
    book_role = manifest["book_role"]
    combined_hash = _sha16(json.dumps([c["content_hash"] for c in chapter_dossiers]) + book_role)

    executive_summary = ""
    dm_usage_guide = ""
    major_themes: list[str] = []
    mode = "extractive"

    if client is not None and chapter_dossiers:
        ch_lines = [
            f"- **{c['title']}** ({c['manual_path']}): {c['overview']} | Tables: {', '.join(c['key_tables'][:4])}"
            for c in chapter_dossiers
        ]
        prompt = (
            f"You are creating the compact Level 3 Executive Book Brain Card (~400-800 words) for an AI Dungeon Master.\n"
            f"Book: {manifest['display_title']} ({book_id.upper()}) | Role: {book_role} | Edition: {manifest.get('edition', 'AD&D 1e')}\n\n"
            "Synthesize these Level 2 Chapter Dossiers into STRICT JSON ONLY:\n"
            '{\n'
            '  "executive_summary": "1 concise paragraph describing what this book contains and its scope",\n'
            '  "dm_usage_guide": "2-4 sentences telling an AI DM how and when to use this book during campaign prep and live sessions",\n'
            '  "major_themes": ["6 to 10 top subsystems, themes, or campaign pillars in this book"]\n'
            '}\n\n'
            "CHAPTER DOSSIERS:\n" + "\n".join(ch_lines)[:10000]
        )
        raw = client.chat(model, prompt, temperature=0.1, num_ctx=8192, num_predict=900, json_mode=True, think=False)
        parsed = _safe_json_parse(raw)
        if parsed and parsed.get("executive_summary"):
            executive_summary = str(parsed["executive_summary"]).strip()
            dm_usage_guide = str(parsed.get("dm_usage_guide") or "").strip()
            major_themes = [str(x).strip() for x in (parsed.get("major_themes") or []) if str(x).strip()][:12]
            mode = f"llm:{model}"

    if not executive_summary:
        top_titles = [c["title"] for c in chapter_dossiers[:10]]
        executive_summary = (
            f"{manifest['display_title']} ({book_role}) spanning {manifest['stats']['decoded_pages']}/"
            f"{manifest['stats']['total_pages']} decoded pages across {len(chapter_dossiers)} chapters: "
            + ", ".join(top_titles)
            + "."
        )
        dm_usage_guide = (
            f"Use Fast Lane 768-d search for exact rule/table lookups in {book_id.upper()}, "
            f"or drill into chapter dossiers below for subsystem/area context."
        )
        major_themes = [c["title"] for c in chapter_dossiers[:10]]

    top_tables = []
    seen_t: set[str] = set()
    for c in chapter_dossiers:
        for t in c.get("key_tables") or []:
            if t.lower() not in seen_t:
                seen_t.add(t.lower())
                top_tables.append({"title": t, "chapter": c["title"], "manual_path": c["manual_path"]})
            if len(top_tables) >= 20:
                break

    return {
        "level": 3,
        "id": f"{book_id}:book_summary",
        "book_id": book_id,
        "book_role": book_role,
        "display_title": manifest["display_title"],
        "edition": manifest.get("edition", "AD&D 1e"),
        "uri": f"gygaix://{book_id}",
        "manual_path": "README.md",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "content_hash": combined_hash,
        "summarizer_mode": mode,
        "stats": manifest["stats"],
        "executive_summary": executive_summary,
        "dm_usage_guide": dm_usage_guide,
        "major_themes": major_themes,
        "top_tables": top_tables,
        "chapter_directory": [
            {
                "id": c["id"],
                "uri": c["uri"],
                "title": c["title"],
                "manual_path": c["manual_path"],
                "status": c["status"],
                "when_to_consult": c["when_to_consult"],
            }
            for c in chapter_dossiers
        ],
    }


def _render_chapter_dossier_md(d: dict[str, Any]) -> str:
    lines = [
        f"# Chapter Dossier: {d['title']}",
        f"> **Book:** `{d['book_id']}` ({d['book_role']}) · **URI:** `{d['uri']}` · **Manual:** [{d['manual_path']}](../manual/{d['manual_path']})\n",
        "## Overview",
        d["overview"],
        "",
        "## When To Consult",
        d["when_to_consult"],
        "",
    ]
    if d.get("highlights"):
        lines.append("## Key Highlights")
        for h in d["highlights"]:
            lines.append(f"- {h}")
        lines.append("")
    if d.get("key_tables"):
        lines.append("## Key Tables")
        for t in d["key_tables"]:
            lines.append(f"- {t}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _render_book_brief_md(b: dict[str, Any]) -> str:
    lines = [
        f"# {b['display_title']} — Executive Book Brain",
        f"> **Book ID:** `{b['book_id']}` · **Role:** `{b['book_role']}` · **Edition:** {b['edition']} · **Mode:** `{b['summarizer_mode']}`",
        f"> **Coverage:** {b['stats']['decoded_pages']}/{b['stats']['total_pages']} pages decoded ({b['stats']['verified_pages']} verified) · {b['stats']['tables']} tables · {b['stats']['maps']} maps\n",
        "## Executive Summary",
        b["executive_summary"],
        "",
        "## AI DM Usage Guide",
        b["dm_usage_guide"],
        "",
    ]
    if b.get("major_themes"):
        lines.append("## Major Pillars / Themes")
        lines.append(", ".join(f"**{t}**" for t in b["major_themes"]))
        lines.append("")
    lines.append("## Chapter Directory")
    for c in b.get("chapter_directory") or []:
        lines.append(f"- **[{c['title']}](../manual/{c['manual_path']})** (`{c['status']}`): {c['when_to_consult']}")
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def summarize_book_package(
    book_id: str,
    book_root: Path,
    *,
    ollama_url: str = DEFAULT_LAN_OLLAMA_URL,
    model: str = "gemma4:latest",
    force: bool = False,
    extractive_only: bool = False,
    book_role_override: Optional[str] = None,
    log_cb: Optional[Callable[[str], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """
    Runs incremental SHA-256 hash-cached Level 1 -> Level 2 -> Level 3 Map-Reduce summarization
    for a composed book package. Automatically composes the manual first if missing.
    """
    book_root = Path(book_root)
    pkg_dir = book_root / "package"
    manifest_path = pkg_dir / "manifest.json"
    if not manifest_path.exists() or book_role_override:
        manifest = compose_book_package(book_id, book_root, book_role_override=book_role_override)
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    book_role = manifest["book_role"]
    sum_dir = pkg_dir / "summaries"
    sec_dir = sum_dir / "sections"
    ch_dir = sum_dir / "chapters"
    for d in (sum_dir, sec_dir, ch_dir):
        d.mkdir(parents=True, exist_ok=True)

    client: Optional[OllamaClient] = None
    if not extractive_only:
        cand = OllamaClient(ollama_url, timeout_s=180)
        if cand.is_reachable():
            client = cand
        elif log_cb:
            log_cb(f"LAN Ollama unreachable at {ollama_url}; falling back to fast deterministic extractive Map-Reduce.")

    chapters = manifest.get("chapters") or []
    all_section_cards: list[dict[str, Any]] = []
    all_chapter_dossiers: list[dict[str, Any]] = []
    cached_sections = 0
    computed_sections = 0
    cached_chapters = 0
    computed_chapters = 0

    for ch_meta in chapters:
        if stop_check and stop_check():
            break
        if ch_meta.get("decoded_pages", 0) == 0:
            continue
        ch_md_path = pkg_dir / "manual" / ch_meta["rel_path"]
        if not ch_md_path.exists():
            continue
        ch_md = ch_md_path.read_text(encoding="utf-8")
        sections = _split_chapter_into_sections(ch_md, ch_meta)

        ch_sec_cards: list[dict[str, Any]] = []
        for sec in sections:
            if stop_check and stop_check():
                break
            sec_path = sec_dir / f"{sec['slug']}.json"
            reused = False
            if sec_path.exists() and not force:
                try:
                    prev = json.loads(sec_path.read_text(encoding="utf-8"))
                    if (
                        prev.get("content_hash") == sec["content_hash"]
                        and prev.get("book_role") == book_role
                        and (extractive_only or client is None or str(prev.get("summarizer_mode", "")).startswith("llm:"))
                    ):
                        ch_sec_cards.append(prev)
                        cached_sections += 1
                        reused = True
                except Exception:
                    pass
            if not reused:
                if client is not None:
                    card = _llm_section_card(sec, ch_meta, book_id, book_role, client, model)
                else:
                    card = _extractive_section_card(sec, ch_meta, book_id, book_role)
                sec_path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
                ch_sec_cards.append(card)
                computed_sections += 1

        all_section_cards.extend(ch_sec_cards)

        # Level 2 Reduce for chapter (hash-cached)
        ch_hash_key = _sha16(json.dumps([c["content_hash"] for c in ch_sec_cards]) + book_role)
        ch_json_path = ch_dir / f"{ch_meta['slug']}.json"
        ch_md_out = ch_dir / f"{ch_meta['slug']}.md"
        reused_ch = False
        if ch_json_path.exists() and not force:
            try:
                prev_ch = json.loads(ch_json_path.read_text(encoding="utf-8"))
                if (
                    prev_ch.get("content_hash") == ch_hash_key
                    and (extractive_only or client is None or str(prev_ch.get("summarizer_mode", "")).startswith("llm:"))
                ):
                    all_chapter_dossiers.append(prev_ch)
                    cached_chapters += 1
                    reused_ch = True
            except Exception:
                pass
        if not reused_ch:
            dossier = _reduce_chapter_dossier(ch_meta, ch_sec_cards, book_id, book_role, client, model)
            ch_json_path.write_text(json.dumps(dossier, indent=2, ensure_ascii=False), encoding="utf-8")
            ch_md_out.write_text(_render_chapter_dossier_md(dossier), encoding="utf-8")
            all_chapter_dossiers.append(dossier)
            computed_chapters += 1
            if log_cb:
                log_cb(f"Summarized chapter '{ch_meta['title']}' ({len(ch_sec_cards)} sections, mode={dossier['summarizer_mode']})")

    # Level 3 Reduce: Book Executive Brief
    book_brief = _reduce_book_brief(manifest, all_chapter_dossiers, client, model)
    (sum_dir / "book_brief.json").write_text(json.dumps(book_brief, indent=2, ensure_ascii=False), encoding="utf-8")
    (sum_dir / "book_brief.md").write_text(_render_book_brief_md(book_brief), encoding="utf-8")

    return {
        "book_id": book_id,
        "book_role": book_role,
        "mode": book_brief["summarizer_mode"],
        "sections_total": len(all_section_cards),
        "sections_computed": computed_sections,
        "sections_cached": cached_sections,
        "chapters_total": len(all_chapter_dossiers),
        "chapters_computed": computed_chapters,
        "chapters_cached": cached_chapters,
        "book_brief": book_brief,
        "chapter_dossiers": all_chapter_dossiers,
        "section_cards": all_section_cards,
    }


def build_summary_graph_nodes_and_edges(
    book_id: str,
    summary_result: dict[str, Any],
    existing_leaf_nodes: Optional[list[dict[str, Any]]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Converts Level 1/2/3 Map-Reduce summaries into canonical SemanticNode dicts + SUMMARIZES edges
    ready to upsert into `knowledge/dnd_rules.db` with 768-d vectors.
    """
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    book_brief = summary_result["book_brief"]
    chapter_dossiers = summary_result.get("chapter_dossiers") or []
    section_cards = summary_result.get("section_cards") or []

    # Map printed_page -> leaf node IDs so Level 1 sections connect down to Level 0 rules/tables/maps!
    leaves_by_page: dict[int, list[str]] = {}
    for ln in existing_leaf_nodes or []:
        if ln.get("node_type") in ("book_summary", "chapter_summary", "section_summary"):
            continue
        for p in ln.get("pages") or []:
            leaves_by_page.setdefault(int(p), []).append(ln["id"])

    # Level 3 Book Summary node
    book_md = (
        f"{book_brief['executive_summary']}\n\n"
        f"**DM Usage:** {book_brief['dm_usage_guide']}\n\n"
        f"**Themes:** {', '.join(book_brief.get('major_themes') or [])}"
    )
    nodes.append(
        {
            "id": book_brief["id"],
            "book_id": book_id,
            "node_type": "book_summary",
            "title": f"{book_brief['display_title']} (Book Brief)",
            "breadcrumb": [book_id.upper(), "BOOK_BRIEF"],
            "pages": [],
            "categories": [book_brief["book_role"]],
            "themes": (book_brief.get("major_themes") or [])[:6],
            "metanyms": [book_brief["book_role"], book_brief["display_title"]],
            "intent": f"Executive Level-3 Book Brain for {book_brief['display_title']} ({book_brief['book_role']}).",
            "content_markdown": book_md,
            "structured_data": {
                "level": 3,
                "book_role": book_brief["book_role"],
                "uri": book_brief["uri"],
                "manual_path": book_brief["manual_path"],
                "drill_down_ids": [c["id"] for c in chapter_dossiers],
            },
            "citation": {"book_id": book_id, "uri": book_brief["uri"], "manual_path": book_brief["manual_path"]},
        }
    )

    # Level 2 Chapter Dossier nodes
    for ch in chapter_dossiers:
        ch_md = (
            f"{ch['overview']}\n\n"
            f"**When to consult:** {ch['when_to_consult']}\n\n"
            + ("\n".join(f"- {h}" for h in (ch.get("highlights") or [])))
        )
        nodes.append(
            {
                "id": ch["id"],
                "book_id": book_id,
                "node_type": "chapter_summary",
                "title": ch["title"],
                "breadcrumb": [book_id.upper(), ch["title"]],
                "pages": ch.get("printed_pages") or [],
                "categories": [ch["book_role"]],
                "themes": (ch.get("highlights") or [])[:4],
                "metanyms": (ch.get("entities") or [])[:12],
                "intent": ch["when_to_consult"],
                "content_markdown": ch_md.strip(),
                "structured_data": {
                    "level": 2,
                    "uri": ch["uri"],
                    "manual_path": ch["manual_path"],
                    "key_tables": ch.get("key_tables") or [],
                    "drill_down_ids": ch.get("section_ids") or [],
                },
                "citation": {"book_id": book_id, "uri": ch["uri"], "manual_path": ch["manual_path"], "printed_pages": ch.get("printed_pages") or []},
            }
        )
        edges.append({"source": book_brief["id"], "target": ch["id"], "type": "SUMMARIZES"})

    # Level 1 Section Card nodes
    for sec in section_cards:
        sec_md = (
            "\n".join(f"- {b}" for b in (sec.get("tldr") or []))
            + (f"\n\n**When to consult:** {sec['when_to_consult']}" if sec.get("when_to_consult") else "")
        )
        drill_leaves: list[str] = []
        seen_l: set[str] = set()
        for p in sec.get("printed_pages") or []:
            for lid in leaves_by_page.get(int(p), []):
                if lid not in seen_l:
                    seen_l.add(lid)
                    drill_leaves.append(lid)
                    edges.append({"source": sec["id"], "target": lid, "type": "SUMMARIZES"})

        ch_node_id = f"{book_id}:ch_summary:{sec['chapter_slug']}"
        edges.append({"source": ch_node_id, "target": sec["id"], "type": "SUMMARIZES"})
        nodes.append(
            {
                "id": sec["id"],
                "book_id": book_id,
                "node_type": "section_summary",
                "title": sec["title"],
                "breadcrumb": [book_id.upper(), sec["chapter_title"], sec["title"]],
                "pages": sec.get("printed_pages") or [],
                "categories": [sec["book_role"]],
                "themes": (sec.get("key_points") or [])[:4],
                "metanyms": (sec.get("entities") or [])[:10],
                "intent": sec.get("when_to_consult") or f"Section summary for {sec['title']}.",
                "content_markdown": sec_md.strip(),
                "structured_data": {
                    "level": 1,
                    "uri": sec["uri"],
                    "manual_path": sec["manual_path"],
                    "key_tables": sec.get("key_tables") or [],
                    "media_assets": sec.get("media_assets") or [],
                    "drill_down_ids": drill_leaves[:30],
                },
                "citation": {"book_id": book_id, "uri": sec["uri"], "manual_path": sec["manual_path"], "printed_pages": sec.get("printed_pages") or []},
            }
        )

    return nodes, edges


# ----------------------------------------------------------------------
# Level 4: Unified Cross-Book AI DM Library Catalog
# ----------------------------------------------------------------------
def build_library_catalog(workspace_dir: Path, knowledge_dir: Path) -> dict[str, Any]:
    """
    Scans all books in `workspace/` and compiles `knowledge/library_catalog.json` —
    the AI DM's unified bookshelf with book_role, coverage, executive briefs, and entry URIs.
    """
    workspace_dir = Path(workspace_dir)
    knowledge_dir = Path(knowledge_dir)
    knowledge_dir.mkdir(parents=True, exist_ok=True)

    books_entries: list[dict[str, Any]] = []
    if workspace_dir.exists():
        for bdir in sorted(p for p in workspace_dir.iterdir() if p.is_dir()):
            book_id = bdir.name
            pkg_dir = bdir / "package"
            manifest_path = pkg_dir / "manifest.json"
            brief_path = pkg_dir / "summaries" / "book_brief.json"
            dec_dir = bdir / "pages_decoded"
            lay_dir = bdir / "layouts"
            if not lay_dir.exists():
                lay_dir = bdir / "pages_layout"

            dec_count = len(list(dec_dir.glob("decoded_p-*.json"))) if dec_dir.exists() else 0
            lay_count = len(list(lay_dir.glob("layout_p-*.json"))) if lay_dir.exists() else 0
            if dec_count == 0 and lay_count == 0 and not manifest_path.exists():
                continue

            meta = load_book_meta(bdir, book_id)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
            brief = json.loads(brief_path.read_text(encoding="utf-8")) if brief_path.exists() else None

            entry = {
                "book_id": book_id,
                "book_role": (manifest or meta)["book_role"],
                "display_title": (manifest or meta)["display_title"],
                "edition": (manifest or meta).get("edition", "AD&D 1e"),
                "uri": f"gygaix://{book_id}",
                "packaged": manifest is not None,
                "summarized": brief is not None,
                "stats": (manifest or {}).get("stats") or {
                    "decoded_pages": dec_count,
                    "total_pages": lay_count or dec_count,
                    "verified_pages": 0,
                    "chapters": 0,
                    "tables": 0,
                    "maps": 0,
                },
                "executive_summary": (brief or {}).get("executive_summary"),
                "dm_usage_guide": (brief or {}).get("dm_usage_guide"),
                "major_themes": (brief or {}).get("major_themes") or [],
                "chapter_count": len((manifest or {}).get("chapters") or []),
                "manual_readme": f"/api/books/{book_id}/manual/README.md" if manifest else None,
            }
            books_entries.append(entry)

    catalog = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total_books": len(books_entries),
        "by_role": {
            role: [b["book_id"] for b in books_entries if b["book_role"] == role]
            for role in BOOK_ROLES
            if any(b["book_role"] == role for b in books_entries)
        },
        "books": books_entries,
    }
    out_path = knowledge_dir / "library_catalog.json"
    out_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    return catalog
