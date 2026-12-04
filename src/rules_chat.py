"""
Engine 2 Bridge — Grounded Multi-Shot Rules & Campaign Chat (`src/rules_chat.py`).

Smarter Bidirectional Pyramid + Intent-Routed 10-Page Context Engine for Local `gemma4`:
  - Upward Pyramid   : Block/Page (L0) -> Section (L1) -> Chapter (L2) -> Book Brief (L3)
  - Downward Drill   : Book (L3) -> Chapter (L2) -> Section (L1) -> Page -> Exact Block/Table (L0)
  - 5 Intent Modes   : `character_sheet_only`, `character_available`, `compare_contrast`,
                       `general_overview`, `specific_drilldown` (Zero-LLM Tier 1 -> Micro-LLM Tier 2)

Explicit 10-Page Context Budget (`num_ctx=16384`, `think=False`):
  - 5 pages (~19,000 chars): Rules / Content Context (Pyramid Summaries + Focused Blocks +
                             Canonical Pages, auto-switching to Map-Reduce when broad lists > 5p)
  - 1 page  (~3,800 chars):  DM / Session Plan (optional)
  - 1 page  (~3,800 chars):  Journey Narrative / Campaign Log (optional)
  - 1 page  (~3,800 chars):  Character Profile / Party Sheet (optional)
  - 1 page  (~3,800 chars):  Immediate Chat History (verbatim recent + auto-summarized older)
  - 1 page  (~3,800 chars):  System Prompt & Output Headroom
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Optional

from src.book_cursor import OllamaClient, resolve_pdf_page_from_anchors
from src.chat_intent import analyze_chat_intent

PAGE_CHARS = 3800  # ~1 dense printed AD&D 1e page (~950 tokens)
SLOT_BUDGETS_PAGES = {
    "rules": 5.0,
    "plan": 1.0,
    "narrative": 1.0,
    "character": 1.0,
    "history": 1.0,
    "system_out": 1.0,
}


def _trim_to_budget(text: str, max_chars: int) -> str:
    s = (text or "").strip()
    if not s or len(s) <= max_chars:
        return s
    cut = s[: max(0, max_chars - 24)].rsplit("\n", 1)[0]
    if len(cut) < max_chars * 0.6:
        cut = s[: max(0, max_chars - 24)].rsplit(" ", 1)[0]
    return cut.rstrip() + "\n... [trimmed to budget]"


def _render_page_md_from_doc(page_doc: dict[str, Any]) -> str:
    """Clean canonical Markdown for a single decoded page (respecting canonical_markdown -> blocks)."""
    if (page_doc.get("canonical_markdown") or "").strip():
        return str(page_doc["canonical_markdown"]).strip()
    if (page_doc.get("polished_markdown") or "").strip():
        return str(page_doc["polished_markdown"]).strip()

    lines: list[str] = []
    hdrs = page_doc.get("running_headers") or []
    p_lbl = page_doc.get("printed_page") or page_doc.get("pdf_page")
    if hdrs:
        lines.append(f"## {hdrs[0]} *(p. {p_lbl})*")
    for blk in page_doc.get("blocks") or []:
        role = blk.get("role", "paragraph")
        if role in ("running_header", "page_number", "noise"):
            continue
        content = (blk.get("content") or "").strip()
        if not content:
            continue
        if role == "header":
            lines.append(f"### {content.lstrip('#').strip()}")
        elif role == "caption":
            lines.append(f"*{content}*")
        elif role == "footnote":
            lines.append(f"> {content}")
        else:
            lines.append(content)
    return "\n\n".join(lines).strip()


def _load_decoded_page(workspace_dir: Path, book_id: str, pdf_page: int) -> Optional[dict[str, Any]]:
    p = workspace_dir / book_id / "pages_decoded" / f"decoded_p-{pdf_page}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _resolve_reader_url(workspace_dir: Path, book_id: str, printed_page: Any) -> Optional[str]:
    reg_path = workspace_dir / book_id / "package" / "citation_registry.json"
    if not reg_path.exists() or printed_page is None:
        return None
    try:
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        mp = (reg.get("by_printed_page") or {}).get(str(printed_page))
        if mp:
            fp, _, anc = mp.partition("#")
            return f"/reader?book={book_id}&file={fp}" + (f"#{anc}" if anc else "")
    except Exception:
        pass
    return None


def _get_indexed_books(kb: Any) -> list[str]:
    try:
        with kb._connect() as conn:
            rows = conn.execute("SELECT DISTINCT book_id FROM nodes ORDER BY book_id").fetchall()
            return [r["book_id"] for r in rows if r["book_id"]]
    except Exception:
        return []


# ======================================================================
# 1. Immediate History Compaction (1-Page Ephemeral Chat Budget)
# ======================================================================
def compact_chat_history(
    messages: list[dict[str, str]],
    existing_summary: str,
    llm_client: Optional[OllamaClient],
    model: str,
    max_chars: int = PAGE_CHARS,
    keep_recent_turns: int = 4,
) -> tuple[str, list[dict[str, str]], bool]:
    """
    Fits conversation history cleanly inside the 1-page (~3,800 char) Immediate History budget:
      - Keeps the most recent turns verbatim (excluding the current pending user prompt).
      - Summarizes older turns into `ephemeral_summary` whenever total chars exceed `max_chars`.
    """
    prior = [m for m in messages[:-1] if (m.get("content") or "").strip()]
    if not prior:
        return existing_summary.strip(), [], False

    def _msg_chars(ms: list[dict[str, str]]) -> int:
        return sum(len(m.get("content") or "") + 16 for m in ms)

    summary = (existing_summary or "").strip()
    if len(summary) + _msg_chars(prior) <= max_chars:
        return summary, prior, False

    keep_n = min(len(prior), max(2, keep_recent_turns))
    older = prior[:-keep_n]
    recent = prior[-keep_n:]

    recent_cap = int(max_chars * 0.68)
    trimmed_recent: list[dict[str, str]] = []
    per_msg_cap = max(320, recent_cap // max(1, len(recent)))
    for m in recent:
        trimmed_recent.append({"role": m.get("role", "user"), "content": _trim_to_budget(m.get("content") or "", per_msg_cap)})

    did_sum = False
    if older:
        older_blob = "\n".join(f"{m.get('role', 'user').upper()}: {_trim_to_budget(m.get('content') or '', 500)}" for m in older)
        sum_budget = max(450, max_chars - _msg_chars(trimmed_recent) - 80)
        if llm_client is not None and llm_client.is_reachable():
            prompt = (
                "Compress this earlier D&D rules/campaign conversation into a crisp factual summary "
                "(<= 160 words). Preserve character names, spell/rule names, page citations [BOOK p.N], "
                "and unresolved questions. Output ONLY the summary bullet list.\n\n"
                + (f"PREVIOUS SUMMARY:\n{summary}\n\n" if summary else "")
                + f"NEW OLDER TURNS:\n{older_blob}"
            )
            try:
                out = llm_client.chat(
                    model,
                    prompt,
                    temperature=0.0,
                    num_ctx=4096,
                    num_predict=260,
                    think=False,
                ).strip()
                if out:
                    summary = _trim_to_budget(out, sum_budget)
                    did_sum = True
            except Exception:
                pass
        if not did_sum:
            bullets = [f"- {m.get('role','user')}: {(m.get('content') or '').strip().splitlines()[0][:140]}" for m in older[-6:]]
            merged = ((summary + "\n") if summary else "") + "\n".join(bullets)
            summary = _trim_to_budget(merged, sum_budget)
            did_sum = True

    return summary, trimmed_recent, did_sum


# ======================================================================
# 2. Backwards-Compatible Follow-Up Rewriter Wrapper (Delegates to chat_intent)
# ======================================================================
def rewrite_followup_query(
    user_query: str,
    recent_messages: list[dict[str, str]],
    history_summary: str,
    character_profile: str,
    llm_client: Optional[OllamaClient],
    model: str,
) -> tuple[str, str]:
    """Backwards-compatible wrapper around `analyze_chat_intent()` returning `(search_query, legacy_intent)`."""
    res = analyze_chat_intent(
        user_query,
        recent_messages=recent_messages,
        history_summary=history_summary,
        character_text=character_profile,
        llm_client=llm_client,
        model=model,
    )
    return res["search_query"], res["legacy_intent"]


# ======================================================================
# 2B. Direct <1ms TOC / Back-Index / List-of-Tables Fast-Path Lookup
# ======================================================================
_BM_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "available", "be", "best", "between", "by",
    "can", "compare", "contrast", "do", "does", "for", "from", "give", "have", "how",
    "i", "in", "is", "it", "list", "me", "more", "much", "my", "of", "on", "or",
    "per", "please", "rules", "should", "show", "tell", "that", "the", "their", "them",
    "these", "this", "those", "to", "use", "vs", "versus", "what", "when", "where",
    "which", "who", "why", "with", "work", "works", "you", "your",
}


def _tokenize_nav_query(query: str) -> list[str]:
    toks = [t for t in re.findall(r"[a-z0-9]+", (query or "").lower()) if len(t) >= 2 and t not in _BM_STOPWORDS]
    # Keep order, deduplicate
    return list(dict.fromkeys(toks))


def _score_title_match(title: str, q_tokens: list[str], raw_q_low: str) -> float:
    if not title or not q_tokens:
        return 0.0
    t_low = title.lower()
    t_toks = set(re.findall(r"[a-z0-9]+", t_low))
    if not t_toks:
        return 0.0
    # Match exact token or simple singular/plural stem
    matched = 0
    for qt in q_tokens:
        if qt in t_toks or (len(qt) >= 4 and (qt.rstrip("s") in t_toks or (qt + "s") in t_toks)):
            matched += 1
    if matched == 0:
        return 0.0
    # Require >= 2 tokens matched unless the title itself is a 1-word exact match (e.g., "Sages", "Hirelings", "Morale")
    if matched == 1 and len(q_tokens) >= 2 and len(t_toks) > 2:
        return 0.0
    coverage_q = matched / float(len(q_tokens))
    coverage_t = matched / float(max(1, len(t_toks)))
    score = (coverage_q * 0.55) + (coverage_t * 0.45)
    if len(t_low) >= 4 and t_low in raw_q_low:
        score += 0.35
    return round(score, 3)


def lookup_book_map_fast_path(
    query: str,
    workspace_dir: Path,
    *,
    book_ids: Optional[list[str]] = None,
    intent_mode: str = "specific_drilldown",
    max_hits: int = 8,
) -> list[dict[str, Any]]:
    """
    Deterministic <1ms lookup directly against each book's pre-read `book_map.json`:
      1. List of Tables (`table_directory`) + Stage 3 `tables_executable.json`
      2. Front Table of Contents (`chapters` & `subsections` with exact page spans)
      3. Back-of-Book Index (`page_topics`)
    Acts just like a human DM flipping straight to the TOC, List of Tables, or Back Index!
    """
    ws = Path(workspace_dir)
    if not ws.exists():
        return []
    q_tokens = _tokenize_nav_query(query)
    if not q_tokens:
        return []
    raw_q_low = (query or "").lower()
    wants_table = any(k in raw_q_low for k in ("table", "chart", "matrix", "roll", "generator", "random", "cost"))
    is_broad = intent_mode in ("general_overview", "character_available")

    allowed = {b.strip().lower() for b in (book_ids or []) if b and b.strip()} or None
    hits: list[dict[str, Any]] = []

    for bdir in sorted(p for p in ws.iterdir() if p.is_dir()):
        bid = bdir.name.lower()
        if allowed and bid not in allowed:
            continue
        bm_path = bdir / "book_map.json"
        if not bm_path.exists():
            continue
        try:
            bm = json.loads(bm_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        # 1. List of Tables (`table_directory`)
        for ent in bm.get("table_directory") or []:
            title = str(ent.get("title") or "")
            sc = _score_title_match(title, q_tokens, raw_q_low)
            if sc >= 0.42:
                pr_p = int(ent.get("printed_page") or 0)
                pdf_p = int(ent.get("pdf_page") or resolve_pdf_page_from_anchors(pr_p, bm))
                if pdf_p > 0:
                    hits.append({
                        "book_id": bid,
                        "source": "table_list",
                        "title": title,
                        "printed_pages": [pr_p] if pr_p > 0 else [],
                        "pdf_pages": [pdf_p],
                        "score": round(sc + (0.20 if wants_table else 0.08), 3),
                    })

        # 2. Front TOC (`chapters` & `subsections`)
        for ch in bm.get("chapters") or []:
            ch_title = str(ch.get("title") or "")
            ch_sc = _score_title_match(ch_title, q_tokens, raw_q_low)
            if ch_sc >= 0.45:
                ps = int(ch.get("pdf_start") or 0)
                pe = int(ch.get("pdf_end") or ps)
                if ps > 0:
                    span_cap = 8 if is_broad else 3
                    pdf_span = list(range(ps, min(pe, ps + span_cap - 1) + 1))
                    pr_s = int(ch.get("printed_start") or ps)
                    pr_e = int(ch.get("printed_end") or pr_s)
                    hits.append({
                        "book_id": bid,
                        "source": "toc_chapter",
                        "title": ch_title,
                        "printed_pages": list(range(pr_s, min(pr_e, pr_s + span_cap - 1) + 1)),
                        "pdf_pages": pdf_span,
                        "score": round(ch_sc + (0.18 if is_broad else 0.05), 3),
                    })
            for sub in ch.get("subsections") or []:
                sub_title = str(sub.get("title") or "")
                sub_sc = _score_title_match(sub_title, q_tokens, raw_q_low)
                if sub_sc >= 0.45:
                    pr_p = int(sub.get("printed_page") or 0)
                    pdf_p = resolve_pdf_page_from_anchors(pr_p, bm) if pr_p > 0 else 0
                    if pdf_p > 0:
                        hits.append({
                            "book_id": bid,
                            "source": "toc_section",
                            "title": f"{ch_title} > {sub_title}",
                            "printed_pages": [pr_p],
                            "pdf_pages": [pdf_p],
                            "score": round(sub_sc + 0.10, 3),
                        })

        # 3. Back-of-Book Index (`page_topics`: printed_page -> [topics])
        topic_pages: dict[str, set[int]] = {}
        for p_str, topics in (bm.get("page_topics") or {}).items():
            if not str(p_str).isdigit():
                continue
            pr_p = int(p_str)
            for t in topics or []:
                if t:
                    topic_pages.setdefault(str(t), set()).add(pr_p)
        for topic, pr_set in topic_pages.items():
            sc = _score_title_match(topic, q_tokens, raw_q_low)
            if sc >= 0.48:
                pr_sorted = sorted(pr_set)[:6]
                pdf_sorted = sorted({resolve_pdf_page_from_anchors(p, bm) for p in pr_sorted if p > 0})
                if pdf_sorted:
                    hits.append({
                        "book_id": bid,
                        "source": "back_index",
                        "title": topic,
                        "printed_pages": pr_sorted,
                        "pdf_pages": pdf_sorted,
                        "score": round(sc + 0.12, 3),
                    })

        # 4. Stage 3 Executable Tables (`package/data/tables_executable.json`) with Table Intent!
        tbl_exec_path = bdir / "package" / "data" / "tables_executable.json"
        if tbl_exec_path.exists():
            try:
                tbl_list = json.loads(tbl_exec_path.read_text(encoding="utf-8"))
                for tbl in tbl_list if isinstance(tbl_list, list) else []:
                    t_title = str(tbl.get("title") or "")
                    t_when = str(tbl.get("when_to_use") or "")
                    sc = max(
                        _score_title_match(t_title, q_tokens, raw_q_low),
                        _score_title_match(t_when, q_tokens, raw_q_low) * 0.85,
                    )
                    if sc >= 0.46:
                        pr_list = [int(p) for p in (tbl.get("printed_pages") or []) if isinstance(p, int) and p > 0]
                        pdf_list = sorted({resolve_pdf_page_from_anchors(p, bm) for p in pr_list}) if pr_list else []
                        if pdf_list:
                            hits.append({
                                "book_id": bid,
                                "source": "executable_table",
                                "title": t_title,
                                "printed_pages": pr_list,
                                "pdf_pages": pdf_list,
                                "table_kind": tbl.get("table_kind"),
                                "roll_dice": tbl.get("roll_dice"),
                                "when_to_use": t_when,
                                "score": round(sc + (0.22 if wants_table else 0.08), 3),
                            })
            except Exception:
                pass

    # Deduplicate by (book_id, source, title) keeping highest score
    best_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for h in hits:
        k = (h["book_id"], h["source"], h["title"].lower())
        if k not in best_by_key or h["score"] > best_by_key[k]["score"]:
            best_by_key[k] = h
    out = sorted(best_by_key.values(), key=lambda x: (-x["score"], x["book_id"], x["title"]))
    return out[:max_hits]


# ======================================================================
# 3. Bidirectional Pyramid (`Book -> Chapter -> Section -> Page -> Block`) Hydration
# ======================================================================
def gather_page_candidates(
    query: str,
    kb: Any,
    workspace_dir: Path,
    *,
    book_ids: Optional[list[str]] = None,
    themes: Optional[list[str]] = None,
    categories: Optional[list[str]] = None,
    intent_mode: str = "specific_drilldown",
    compared_entities: Optional[list[str]] = None,
    max_candidates: int = 14,
    expand_seams: bool = True,
) -> dict[str, Any]:
    """
    Bidirectional Top-Down Pyramid + Bottom-Up Vector/Graph Page & Block Retriever:
      - Uses `kb.hierarchical_drill_down()` (`Book -> Chapter -> Section -> Page -> Block`) when available,
        and falls back cleanly to `kb.search_rules()` on lightweight stub KBs.
      - For `compare_contrast` with explicit entities (e.g., `["Cure Serious Wounds", "Neutralize Poison"]`),
        runs balanced per-entity drill-down so every compared item gets guaranteed verbatim representation!
      - For `general_overview` / `character_available`, prioritizes complete Chapter/Section page spans.
      - For `specific_drilldown`, elevates exact Level-0 Focused Blocks/Tables alongside canonical pages.
    """
    target_books = [b.strip().lower() for b in (book_ids or []) if b and b.strip()]
    single_book = target_books[0] if len(target_books) == 1 else None

    page_scores: dict[tuple[str, int], dict[str, Any]] = {}
    graph_notes: list[dict[str, Any]] = []
    seen_graph_ids: set[str] = set()
    pyramid_books: list[dict[str, Any]] = []
    pyramid_chapters: list[dict[str, Any]] = []
    pyramid_sections: list[dict[str, Any]] = []
    focused_blocks: list[dict[str, Any]] = []
    used_pyramid = False
    fast_hit_count = 0
    drill_hit_count = 0

    def _add_page(bid: str, pdf_p: int, score: float, reason: str, title: str = "", node_type: str = "") -> None:
        if not bid or pdf_p <= 0:
            return
        key = (bid.lower(), int(pdf_p))
        cur = page_scores.get(key)
        if cur is None:
            page_scores[key] = {
                "book_id": bid.lower(),
                "pdf_page": int(pdf_p),
                "score": float(score),
                "max_hit": float(score),
                "reasons": [reason],
                "titles": [title] if title else [],
                "node_types": {node_type} if node_type else set(),
            }
        else:
            cur["score"] += float(score) * 0.55
            cur["max_hit"] = max(cur["max_hit"], float(score))
            if reason not in cur["reasons"]:
                cur["reasons"].append(reason)
            if title and title not in cur["titles"]:
                cur["titles"].append(title)
            if node_type:
                cur["node_types"].add(node_type)

    def _extract_pdf_pages(hit: dict[str, Any]) -> list[int]:
        if isinstance(hit.get("pdf_pages"), list) and hit["pdf_pages"]:
            return sorted({int(p) for p in hit["pdf_pages"] if isinstance(p, int) and p > 0})
        cit = hit.get("citation") or {}
        out: list[int] = []
        if isinstance(cit.get("pdf_pages"), list):
            out.extend(int(p) for p in cit["pdf_pages"] if isinstance(p, int) and p > 0)
        if isinstance(cit.get("pdf_page"), int) and cit["pdf_page"] > 0:
            out.append(int(cit["pdf_page"]))
        if not out:
            for p in hit.get("pages") or hit.get("printed_pages") or []:
                if isinstance(p, int) and p > 0:
                    out.append(int(p))
        return sorted(set(out))

    # Build query list: primary query + balanced per-entity queries when comparing specific items
    entity_queries = [e.strip() for e in (compared_entities or []) if e and e.strip()][:4]

    # 0. Direct <1ms TOC / Back-Index / List-of-Tables Fast-Path (`book_map.json` + `tables_executable.json`)
    book_map_hits = lookup_book_map_fast_path(
        query,
        workspace_dir,
        book_ids=target_books or None,
        intent_mode=intent_mode,
        max_hits=8,
    )
    for bmh in book_map_hits:
        src = bmh["source"]
        wt = 0.85 if src in ("table_list", "executable_table", "back_index") else 0.72
        for p in (bmh.get("pdf_pages") or [])[:6]:
            _add_page(bmh["book_id"], p, float(bmh["score"]) * wt, f"bookmap:{src}", bmh.get("title") or "", src)

    if hasattr(kb, "hierarchical_drill_down"):
        # Primary top-down pyramid traversal (`Book -> Chapter -> Section -> Page -> Block`)
        is_broad = intent_mode in ("general_overview", "character_available")
        pyr = kb.hierarchical_drill_down(
            query,
            book_ids=target_books or None,
            themes=themes,
            categories=categories,
            top_books=3,
            top_chapters=5 if is_broad else 3,
            top_sections=8 if is_broad else 5,
            top_blocks=14 if is_broad else 10,
        )
        used_pyramid = bool(pyr.get("used_pyramid"))
        pyramid_books = pyr.get("books") or []
        pyramid_chapters = pyr.get("chapters") or []
        pyramid_sections = pyr.get("sections") or []
        blocks = pyr.get("blocks") or []
        fast_hit_count = len(blocks)
        drill_hit_count = len(pyramid_chapters) + len(pyramid_sections)

        # Weight pyramid sections higher on broad overview/list queries so full spans are captured!
        sec_weight = 0.85 if is_broad else 0.50
        ch_weight = 0.65 if is_broad else 0.30
        blk_weight = 0.75 if is_broad else 1.05

        for rank, ch in enumerate(pyramid_chapters):
            bid = ch["book_id"]
            sc = float(ch.get("score") or 0.45) * ch_weight
            page_cap = 10 if is_broad else 4
            for p in (ch.get("pdf_pages") or [])[:page_cap]:
                _add_page(bid, p, sc, f"pyramid:L2_chapter#{rank + 1}", ch.get("title") or "", "chapter_summary")

        for rank, sec in enumerate(pyramid_sections):
            bid = sec["book_id"]
            sc = float(sec.get("score") or 0.50) * sec_weight
            page_cap = 8 if is_broad else 4
            for p in (sec.get("pdf_pages") or [])[:page_cap]:
                _add_page(bid, p, sc, f"pyramid:L1_section#{rank + 1}", sec.get("title") or "", "section_summary")

        seen_blk_ids: set[str] = set()
        for rank, blk in enumerate(blocks):
            bid = blk["book_id"]
            sc = float(blk.get("score") or 0.55) * blk_weight
            for p in (blk.get("pdf_pages") or [])[:3]:
                _add_page(bid, p, sc, f"pyramid:L0_block#{rank + 1}", blk.get("title") or "", blk.get("node_type") or "")
            if blk["id"] not in seen_blk_ids:
                seen_blk_ids.add(blk["id"])
                focused_blocks.append(blk)

        for rn in (pyr.get("related_notes") or [])[:6]:
            nid = rn.get("id") or ""
            for p in (rn.get("pdf_pages") or [])[:2]:
                _add_page(rn["book_id"], p, 0.35, f"graph:{rn.get('relation') or 'REL'}", rn.get("title") or "", rn.get("node_type") or "")
            if nid and nid not in seen_graph_ids:
                seen_graph_ids.add(nid)
                graph_notes.append(rn)

        # Balanced Per-Entity Drill-Down for `compare_contrast` (e.g., "Cure Serious Wounds vs Neutralize Poison")
        if intent_mode == "compare_contrast" and entity_queries:
            entity_blocks: list[dict[str, Any]] = []
            for ent in entity_queries:
                epyr = kb.hierarchical_drill_down(
                    ent,
                    book_ids=target_books or None,
                    themes=themes,
                    top_books=2,
                    top_chapters=2,
                    top_sections=3,
                    top_blocks=4,
                )
                for rank, blk in enumerate((epyr.get("blocks") or [])[:3]):
                    bid = blk["book_id"]
                    sc = float(blk.get("score") or 0.65) * 1.15
                    for p in (blk.get("pdf_pages") or [])[:2]:
                        _add_page(bid, p, sc, f"compare:{ent[:22]}", blk.get("title") or "", blk.get("node_type") or "")
                    if blk["id"] not in seen_blk_ids:
                        seen_blk_ids.add(blk["id"])
                        blk_copy = dict(blk)
                        blk_copy["compare_entity"] = ent
                        entity_blocks.append(blk_copy)
            # Put explicit compared entity blocks right at the front of focused_blocks!
            focused_blocks = entity_blocks + focused_blocks
    else:
        # Backwards-compatible fallback for stub/legacy KBs without `hierarchical_drill_down`
        fast_hits = kb.search_rules(query, book_id=single_book, top_k=14, expand_graph=True, mode="fast")
        drill_hits = kb.search_rules(query, book_id=single_book, top_k=4, expand_graph=True, mode="drill_down")
        if len(target_books) > 1:
            allowed = set(target_books)
            fast_hits = [h for h in fast_hits if (h.get("book_id") or "").lower() in allowed]
            drill_hits = [h for h in drill_hits if (h.get("book_id") or "").lower() in allowed]
        fast_hit_count = len(fast_hits)
        drill_hit_count = len(drill_hits)

        for rank, h in enumerate(fast_hits):
            bid = (h.get("book_id") or "").lower()
            sc = float(h.get("score") or 0.5)
            for p in _extract_pdf_pages(h):
                _add_page(bid, p, sc, f"768d_hit#{rank + 1}", h.get("title") or "", h.get("node_type") or "")
            if h.get("content_markdown"):
                focused_blocks.append({
                    "id": h.get("id") or f"fast_{rank}",
                    "book_id": bid,
                    "node_type": h.get("node_type") or "rule",
                    "title": h.get("title") or "",
                    "score": sc,
                    "printed_pages": h.get("pages") or [],
                    "pdf_pages": _extract_pdf_pages(h),
                    "content_markdown": (h.get("content_markdown") or "")[:2000],
                })
            # Support BOTH `related_nodes` (real semantic_index) and `graph_neighbors` (legacy stubs)
            neighbors = h.get("related_nodes") or h.get("graph_neighbors") or []
            for nb in neighbors[:4]:
                nb_id = nb.get("id") or ""
                nb_bid = (nb.get("book_id") or bid).lower()
                if len(target_books) > 1 and nb_bid not in set(target_books):
                    continue
                nb_rel = nb.get("relation") or "GRAPH"
                for p in _extract_pdf_pages(nb)[:2]:
                    _add_page(nb_bid, p, sc * 0.45, f"graph:{nb_rel}", nb.get("title") or "", nb.get("node_type") or "")
                if nb_id and nb_id not in seen_graph_ids and nb.get("content_markdown"):
                    seen_graph_ids.add(nb_id)
                    graph_notes.append({
                        "id": nb_id,
                        "book_id": nb_bid,
                        "title": nb.get("title") or nb_id,
                        "relation": nb_rel,
                        "snippet": (nb.get("content_markdown") or "")[:500],
                    })

        for rank, h in enumerate(drill_hits):
            used_pyramid = True
            bid = (h.get("book_id") or "").lower()
            sc = float(h.get("score") or 0.45)
            if h.get("node_type") == "chapter_summary":
                pyramid_chapters.append(h)
            elif h.get("node_type") == "section_summary":
                pyramid_sections.append(h)
            elif h.get("node_type") == "book_summary":
                pyramid_books.append(h)
            for p in _extract_pdf_pages(h)[:6]:
                _add_page(bid, p, sc * 0.7, f"summary_pyramid#{rank + 1}", h.get("title") or "", h.get("node_type") or "")
            # Support BOTH `drill_down` (real semantic_index) and `drill_down_leaves` (legacy stubs)
            leaves = h.get("drill_down") or h.get("drill_down_leaves") or []
            for leaf in leaves[:5]:
                for p in _extract_pdf_pages(leaf)[:2]:
                    _add_page(bid, p, sc * 0.65, "pyramid_leaf", leaf.get("title") or "", leaf.get("node_type") or "")

    ranked = sorted(page_scores.values(), key=lambda x: (-x["score"], x["book_id"], x["pdf_page"]))

    # Optional +/-1 adjacent seam expansion for top anchor pages (tables/lists spanning page breaks)
    if expand_seams and ranked:
        anchors = ranked[:2]
        for anc in anchors:
            bid, p0 = anc["book_id"], anc["pdf_page"]
            for adj in (p0 + 1, p0 - 1):
                if adj > 0 and (bid, adj) not in page_scores:
                    if (workspace_dir / bid / "pages_decoded" / f"decoded_p-{adj}.json").exists():
                        _add_page(bid, adj, anc["max_hit"] * 0.32, f"seam_adj(p-{p0})")
        ranked = sorted(page_scores.values(), key=lambda x: (-x["score"], x["book_id"], x["pdf_page"]))

    # Hydrate full canonical page Markdown for top candidates
    hydrated: list[dict[str, Any]] = []
    for cand in ranked[:max_candidates]:
        bid, pdf_p = cand["book_id"], cand["pdf_page"]
        pdoc = _load_decoded_page(workspace_dir, bid, pdf_p)
        if not pdoc:
            continue
        md = _render_page_md_from_doc(pdoc)
        if not md:
            continue
        printed_p = pdoc.get("printed_page") or pdf_p
        hydrated.append({
            "book_id": bid,
            "pdf_page": pdf_p,
            "printed_page": printed_p,
            "running_headers": pdoc.get("running_headers") or [],
            "score": round(cand["score"], 3),
            "reasons": cand["reasons"][:4],
            "titles": cand["titles"][:3],
            "markdown": md,
            "chars": len(md),
            "reader_url": _resolve_reader_url(workspace_dir, bid, printed_p) or f"/reader?book={bid}",
            "studio_url": f"/?book={bid}&page={pdf_p}",
            "snippet": md[:260].replace("\n", " "),
        })

    return {
        "pages": hydrated,
        "total_candidate_pages": len(ranked),
        "graph_notes": graph_notes[:6],
        "fast_hit_count": fast_hit_count,
        "drill_hit_count": drill_hit_count,
        "pyramid": {
            "used_pyramid": used_pyramid,
            "book_map_hits": book_map_hits,
            "books": [
                {"id": b.get("id"), "book_id": b.get("book_id"), "title": b.get("title"), "score": b.get("score")}
                for b in pyramid_books[:3]
            ],
            "chapters": [
                {
                    "id": c.get("id"),
                    "book_id": c.get("book_id"),
                    "title": c.get("title"),
                    "score": c.get("score"),
                    "printed_pages": c.get("printed_pages") or c.get("pages") or [],
                    "pdf_pages": c.get("pdf_pages") or [],
                    "summary": (c.get("content_markdown") or "")[:360],
                }
                for c in pyramid_chapters[:4]
            ],
            "sections": [
                {
                    "id": s.get("id"),
                    "book_id": s.get("book_id"),
                    "title": s.get("title"),
                    "score": s.get("score"),
                    "printed_pages": s.get("printed_pages") or s.get("pages") or [],
                    "pdf_pages": s.get("pdf_pages") or [],
                    "summary": (s.get("content_markdown") or "")[:360],
                }
                for s in pyramid_sections[:6]
            ],
            "focused_blocks": [
                {
                    "id": bl.get("id"),
                    "book_id": bl.get("book_id"),
                    "node_type": bl.get("node_type"),
                    "title": bl.get("title"),
                    "score": bl.get("score"),
                    "printed_pages": bl.get("printed_pages") or bl.get("pages") or [],
                    "pdf_pages": bl.get("pdf_pages") or [],
                    "compare_entity": bl.get("compare_entity"),
                    "table_intent": (bl.get("structured_data") or {}).get("table_intent") if isinstance(bl.get("structured_data"), dict) else None,
                    "content_markdown": bl.get("content_markdown") or "",
                }
                for bl in focused_blocks[:8]
            ],
        },
    }


# ======================================================================
# 4. Intent-Aware System Prompt & Context Assembly
# ======================================================================
def _build_grounding_system_prompt(indexed_books: list[str], intent_analysis: dict[str, Any]) -> str:
    books_str = ", ".join(b.upper() for b in indexed_books) if indexed_books else "none"
    mode = intent_analysis.get("mode", "specific_drilldown")
    char_p = intent_analysis.get("character_parsed") or {}

    mode_directives = {
        "character_sheet_only": (
            "MODE: CHARACTER SHEET / SPELLBOOK INSPECTION.\n"
            "- Answer directly and concisely from the CHARACTER PROFILE slot below.\n"
            "- Do NOT invent spells, items, or stats that are not listed in the Character Profile.\n"
            "- If the Character Profile is blank or missing the requested info (e.g., spellbook), say so clearly and tell the player what to add to the Character Profile slot."
        ),
        "character_available": (
            "MODE: CHARACTER-ELIGIBLE OPTIONS & AVAILABILITY.\n"
            "- Cross-reference the CHARACTER PROFILE (class, level, ability scores, memorized/spellbook entries) against the RULEBOOK CONTEXT.\n"
            "- Clearly separate: (1) What the character ALREADY has memorized or in their spellbook (if listed), and (2) What is AVAILABLE to prepare/learn from the rulebooks for their class and level.\n"
            "- If a requested spell level exceeds their class/level capability, note that explicitly with citations."
        ),
        "compare_contrast": (
            "MODE: COMPARE, CONTRAST & TACTICAL RECOMMENDATION.\n"
            "- Present a concise Markdown **Comparison Table** comparing the relevant options side-by-side (Key Effect, Range/Area, Duration, Casting Time/Speed, Save/Limitation, `[BOOK p. N]` citation).\n"
            "- Follow the table with a sharp **Best Pick for Your Character** recommendation grounded in the CHARACTER PROFILE, JOURNEY NARRATIVE, and SESSION PLAN (if provided)."
        ),
        "general_overview": (
            "MODE: GENERAL OVERVIEW / COMPLETE LISTING.\n"
            "- Provide a well-structured, comprehensive overview or complete grouped list covering ALL relevant entries found across the chapter/section summaries and scanned pages.\n"
            "- Cite `[BOOK p. N]` on each entry or group, and finish with a 1-line invitation to drill down into any specific entry."
        ),
        "specific_drilldown": (
            "MODE: SPECIFIC RULE / BLOCK DRILL-DOWN.\n"
            "- Focus on exact verbatim mechanics, numbers, dice expressions, ranges, durations, gp costs, and caveats from the FOCUSED BLOCKS and RULEBOOK PAGES.\n"
            "- Cite every concrete mechanic inline as `[BOOK p. N]`."
        ),
    }

    char_note = ""
    if char_p.get("present"):
        bits = [
            f"Name={char_p.get('name') or 'Unknown'}",
            f"Class={char_p.get('class_name') or 'Unspecified'}",
            f"Level={char_p.get('level') or '?'}",
        ]
        if char_p.get("max_spell_level"):
            bits.append(f"AD&D1e Max Spell Level={char_p['max_spell_level']}")
        if char_p.get("abilities"):
            bits.append("Abilities=" + "/".join(f"{k}:{v}" for k, v in char_p["abilities"].items()))
        char_note = f"Parsed Character Summary: {', '.join(bits)}\n"

    return (
        "You are the gygAIx AD&D 1st Edition Rules & Campaign Assistant.\n"
        f"Currently indexed rulebooks in this library: [{books_str}].\n"
        f"{char_note}"
        f"{mode_directives.get(mode, mode_directives['specific_drilldown'])}\n\n"
        "STRICT GROUNDING RULES:\n"
        "1. Answer ONLY from the provided RULEBOOK CONTEXT and campaign/character slots below.\n"
        "2. Cite every specific rule, spell, table value, dice roll, or cost inline as `[BOOK p. N]` "
        "(using the printed page number shown in each header, e.g., `[DMG p. 32]`, `[PH p. 51]`).\n"
        "3. Quote exact dice, ranges, durations, gp costs, and table rows faithfully — NEVER invent AD&D numbers.\n"
        "4. If the user asks about rules/spells from a book NOT yet indexed (e.g., PHB spells when only DMG is indexed), "
        "state that clearly and share whatever related commentary IS present in the provided pages.\n"
        "5. Use clean GitHub-Flavored Markdown."
    )


def _assemble_campaign_slots_block(
    *,
    plan_text: str,
    narrative_text: str,
    character_text: str,
    history_summary: str,
    recent_messages: list[dict[str, str]],
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Formats the 4 x 1-page campaign/history slots with exact budget accounting."""
    sections: list[str] = []
    usage: dict[str, dict[str, Any]] = {}

    def _add_slot(key: str, heading: str, raw: str, pages_cap: float = 1.0) -> None:
        cap = int(PAGE_CHARS * pages_cap)
        trimmed = _trim_to_budget(raw, cap)
        usage[key] = {
            "chars": len(trimmed),
            "budget_chars": cap,
            "pages_used": round(len(trimmed) / float(PAGE_CHARS), 2),
            "budget_pages": pages_cap,
        }
        if trimmed:
            sections.append(f"=== {heading} ===\n{trimmed}")

    _add_slot("plan", "SESSION / DM PLAN (1-PAGE BUDGET)", plan_text, SLOT_BUDGETS_PAGES["plan"])
    _add_slot("narrative", "JOURNEY NARRATIVE (1-PAGE BUDGET)", narrative_text, SLOT_BUDGETS_PAGES["narrative"])
    _add_slot("character", "CHARACTER PROFILE (1-PAGE BUDGET)", character_text, SLOT_BUDGETS_PAGES["character"])

    hist_parts: list[str] = []
    if (history_summary or "").strip():
        hist_parts.append(f"Earlier Chat Summary:\n{history_summary.strip()}")
    if recent_messages:
        hist_parts.append(
            "Recent Turns:\n"
            + "\n".join(f"{m.get('role','user').upper()}: {(m.get('content') or '').strip()}" for m in recent_messages)
        )
    hist_blob = "\n\n".join(hist_parts)
    _add_slot("history", "IMMEDIATE CHAT HISTORY (1-PAGE BUDGET)", hist_blob, SLOT_BUDGETS_PAGES["history"])

    return "\n\n".join(sections), usage


def _format_pyramid_brief_header(pyramid: dict[str, Any], max_chars: int = 2400) -> str:
    """Formats compact Book -> Chapter -> Section orientation cards for broad/overview queries."""
    lines: list[str] = []
    for ch in (pyramid.get("chapters") or [])[:3]:
        p_span = ch.get("printed_pages") or []
        span_lbl = f"pp. {min(p_span)}-{max(p_span)}" if p_span else ""
        lines.append(f"- **Chapter [{(ch.get('book_id') or '').upper()} {span_lbl}] {ch.get('title')}**: {(ch.get('summary') or '').replace(chr(10), ' ')[:260]}")
    for sec in (pyramid.get("sections") or [])[:4]:
        p_span = sec.get("printed_pages") or []
        span_lbl = f"pp. {min(p_span)}-{max(p_span)}" if p_span else ""
        lines.append(f"  - *Section [{(sec.get('book_id') or '').upper()} {span_lbl}] {sec.get('title')}*: {(sec.get('summary') or '').replace(chr(10), ' ')[:220]}")
    if not lines:
        return ""
    return _trim_to_budget("--- [PYRAMID ORIENTATION: BOOK -> CHAPTER -> SECTION] ---\n" + "\n".join(lines), max_chars)


def _format_focused_blocks_section(pyramid: dict[str, Any], max_chars: int = 4200, max_blocks: int = 5) -> str:
    """Formats exact Level-0 Focused Blocks/Tables drilled down from the pyramid."""
    blks = pyramid.get("focused_blocks") or []
    if not blks:
        return ""
    parts: list[str] = []
    used = 0
    for bl in blks[:max_blocks]:
        md = (bl.get("content_markdown") or "").strip()
        if not md:
            continue
        p_list = bl.get("printed_pages") or bl.get("pdf_pages") or []
        p_lbl = f"p. {p_list[0]}" if p_list else ""
        tag = f" | Compare: {bl['compare_entity']}" if bl.get("compare_entity") else ""
        ti = bl.get("table_intent") or {}
        ti_line = ""
        if ti and ti.get("when_to_use"):
            roll_b = f" [Roll: {ti['roll_spec']}]" if ti.get("roll_spec") else ""
            ti_line = f"*Table Intent ({ti.get('table_kind', 'table')}){roll_b}: {ti['when_to_use']}*\n"
        hdr = f"#### [{(bl.get('book_id') or '').upper()} {p_lbl} | {bl.get('node_type')}{tag}] {bl.get('title')}"
        chunk = f"{hdr}\n{ti_line}{_trim_to_budget(md, min(1400, max(350, max_chars - used)))}"
        if used + len(chunk) > max_chars and parts:
            break
        parts.append(chunk)
        used += len(chunk)
    if not parts:
        return ""
    return "--- [TOP-DOWN FOCUSED BLOCKS (BOOK -> CHAPTER -> PAGE -> BLOCK)] ---\n" + "\n\n".join(parts)


def run_rules_chat_turn(
    *,
    messages: list[dict[str, str]],
    kb: Any,
    workspace_dir: Path,
    llm_client: OllamaClient,
    model: str = "gemma4:latest",
    book_ids: Optional[list[str]] = None,
    mode: str = "auto",  # auto | direct | map_reduce
    max_pages: int = 5,
    plan_text: str = "",
    narrative_text: str = "",
    character_text: str = "",
    history_summary: str = "",
) -> dict[str, Any]:
    """
    Executes one smart grounded multi-shot chat turn under the strict 10-page context budget:
      1. Compacts older chat history into the 1-page Immediate History slot.
      2. Analyzes 5W+H + Themes + Metanyms + Character Profile + Granularity Intent Mode.
      3. Routes cleanly:
         - `character_sheet_only` -> Zero-book Character Profile fast path!
         - `general_overview` / `character_available` -> Pyramid Span + Direct or Map-Reduce!
         - `compare_contrast` -> Multi-Entity Block Drill-Down + Comparison Table + Best-For-Me!
         - `specific_drilldown` -> Top-Down `Book -> Chapter -> Page -> Block` Direct 5p!
    """
    t0 = time.time()
    clean_msgs = [
        {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "").strip()}
        for m in (messages or [])
        if str(m.get("content") or "").strip()
    ]
    if not clean_msgs or clean_msgs[-1]["role"] != "user":
        raise ValueError("Latest message must be a non-empty user message.")

    user_q = clean_msgs[-1]["content"]
    max_pages = max(1, min(8, int(max_pages or 5)))
    rules_char_budget = max_pages * PAGE_CHARS

    # 1. Compact older history cleanly into the 1-page Immediate History slot
    updated_summary, recent_msgs, did_summarize_hist = compact_chat_history(
        clean_msgs,
        history_summary,
        llm_client,
        model=model,
        max_chars=PAGE_CHARS,
    )

    # 2. Universal 5W+H + Character Profile + Granularity Intent Analysis (Zero-LLM Tier 1 -> Micro-LLM Tier 2)
    intent_info = analyze_chat_intent(
        user_q,
        recent_messages=recent_msgs,
        history_summary=updated_summary,
        character_text=character_text,
        narrative_text=narrative_text,
        plan_text=plan_text,
        llm_client=llm_client,
        model=model,
    )
    intent_mode = intent_info["mode"]
    rewritten_q = intent_info["search_query"]
    legacy_intent = intent_info["legacy_intent"]
    indexed_books = _get_indexed_books(kb)

    slots_block, slot_usage = _assemble_campaign_slots_block(
        plan_text=plan_text,
        narrative_text=narrative_text,
        character_text=character_text,
        history_summary=updated_summary,
        recent_messages=recent_msgs,
    )
    sys_prompt = _build_grounding_system_prompt(indexed_books, intent_info)

    map_reduce_trace: list[dict[str, Any]] = []
    used_pages: list[dict[str, Any]] = []
    pyramid_trace: dict[str, Any] = {
        "used_pyramid": False,
        "books": [],
        "chapters": [],
        "sections": [],
        "focused_blocks": [],
    }
    total_cand_pages = 0
    strategy_used = "direct_pages"

    # 3. Route Retrieval Based on Intent Mode
    if intent_mode == "character_sheet_only" and not intent_info["needs_books"]:
        # ZERO-BOOK FAST PATH: purely reading the user's Character Profile / Spellbook!
        strategy_used = "character_profile"
        if (character_text or "").strip():
            rules_block = (
                "=== RULEBOOK CONTEXT (SKIPPED — CHARACTER SHEET FAST PATH) ===\n"
                "This question asks strictly about the player's own character sheet / spellbook / inventory. "
                "Answer directly from the CHARACTER PROFILE slot below without pulling unrelated rulebook pages."
            )
        else:
            rules_block = (
                "=== RULEBOOK CONTEXT (SKIPPED — CHARACTER PROFILE EMPTY) ===\n"
                "No Character Profile is currently entered in the Context Slots panel. "
                "Politely let the user know they can paste their character sheet / spellbook / memorized spells "
                "into the 'Character Profile (1p budget)' slot on the right."
            )
    else:
        retrieved = gather_page_candidates(
            rewritten_q,
            kb,
            workspace_dir,
            book_ids=book_ids,
            themes=intent_info.get("themes") or None,
            categories=intent_info.get("categories") or None,
            intent_mode=intent_mode,
            compared_entities=intent_info.get("compared_entities") or None,
            max_candidates=14,
            expand_seams=True,
        )
        cand_pages = retrieved["pages"]
        total_cand_pages = retrieved["total_candidate_pages"]
        pyramid_trace = retrieved["pyramid"]

        # Decide Direct vs. Map-Reduce intelligently based on mode + intent granularity
        is_broad_intent = intent_mode in ("general_overview", "character_available") or (
            intent_mode == "compare_contrast" and not intent_info.get("compared_entities")
        )
        if mode == "map_reduce":
            use_map_reduce = len(cand_pages) > max_pages
        elif mode == "direct":
            use_map_reduce = False
        else:
            use_map_reduce = is_broad_intent and (len(cand_pages) > max_pages)

        if not cand_pages:
            rules_block = (
                "=== RULEBOOK CONTEXT (0 MATCHING PAGES) ===\n"
                f"No pages matched '{rewritten_q}' in indexed books ({', '.join(indexed_books) or 'none'})."
            )
            strategy_used = "no_hits"
        elif use_map_reduce:
            strategy_used = "map_reduce"
            scan_pages = cand_pages[:12]
            used_pages = scan_pages
            batch_size = 3
            mapped_chunks: list[str] = []
            map_goal = (
                "Extract EVERY candidate option/spell/rule with its concise key effect, range/duration, and `[BOOK p. N]` citation so we can compare them."
                if intent_mode == "compare_contrast"
                else "Extract ONLY the facts, spell names, table entries, rules, or numbers from the pages below that help answer the question. Keep it concise (<= 180 words) and cite `[BOOK p. N]` on every bullet."
            )
            for b_idx in range(0, len(scan_pages), batch_size):
                batch = scan_pages[b_idx : b_idx + batch_size]
                batch_labels = [f"{p['book_id'].upper()} p.{p['printed_page']}" for p in batch]
                batch_md = "\n\n".join(
                    f"--- [{p['book_id'].upper()} p. {p['printed_page']} (pdf p-{p['pdf_page']})] ---\n"
                    f"{_trim_to_budget(p['markdown'], PAGE_CHARS)}"
                    for p in batch
                )
                map_prompt = (
                    f"Question: {rewritten_q}\n"
                    f"{map_goal} If nothing in these pages is relevant, reply `NONE`.\n\n"
                    f"{batch_md}"
                )
                m_t0 = time.time()
                m_out = llm_client.chat(
                    model,
                    map_prompt,
                    temperature=0.0,
                    num_ctx=8192,
                    num_predict=360,
                    think=False,
                ).strip()
                m_dt = round(time.time() - m_t0, 2)
                relevant = bool(m_out) and m_out.upper() != "NONE"
                map_reduce_trace.append({
                    "batch": (b_idx // batch_size) + 1,
                    "pages": batch_labels,
                    "elapsed_s": m_dt,
                    "relevant": relevant,
                    "extract": m_out[:500],
                })
                if relevant:
                    mapped_chunks.append(f"[Batch {(b_idx // batch_size) + 1}: {', '.join(batch_labels)}]\n{m_out}")

            pyr_hdr = _format_pyramid_brief_header(pyramid_trace, max_chars=2000)
            combined_maps = "\n\n".join(mapped_chunks) if mapped_chunks else "No relevant entries found across scanned pages."
            body_parts = ([pyr_hdr] if pyr_hdr else []) + [combined_maps]
            rules_block = (
                f"=== MAP-REDUCE RULEBOOK EXTRACTS ({len(scan_pages)} pages scanned in {len(map_reduce_trace)} batches) ===\n"
                f"{_trim_to_budget(chr(10).join(body_parts), rules_char_budget)}"
            )
        else:
            strategy_used = "direct_pages"
            selected = cand_pages[:max_pages]
            selected_ordered = sorted(selected, key=lambda p: (p["book_id"], p["pdf_page"]))
            used_pages = selected_ordered

            parts: list[str] = []
            used_chars = 0

            # Prepend Top-Down Pyramid Orientation (broad/available) OR Focused Blocks (drilldown/compare)!
            if intent_mode in ("general_overview", "character_available"):
                pyr_hdr = _format_pyramid_brief_header(pyramid_trace, max_chars=min(2200, rules_char_budget // 4))
                if pyr_hdr:
                    parts.append(pyr_hdr)
                    used_chars += len(pyr_hdr)
            elif intent_mode in ("specific_drilldown", "compare_contrast"):
                fb_sec = _format_focused_blocks_section(
                    pyramid_trace,
                    max_chars=min(4400, rules_char_budget // 3),
                    max_blocks=6 if intent_mode == "compare_contrast" else 4,
                )
                if fb_sec:
                    parts.append(fb_sec)
                    used_chars += len(fb_sec)

            # Hydrate full canonical pages inside the remaining 5-page Rules budget
            rem_pages_budget = max(1200, rules_char_budget - used_chars)
            per_page_cap = max(2000, rem_pages_budget // max(1, len(selected_ordered)))
            for p in selected_ordered:
                rem = max(0, rules_char_budget - used_chars)
                if rem < 400:
                    break
                body = _trim_to_budget(p["markdown"], min(per_page_cap + 600, rem))
                hdr = f"--- [{p['book_id'].upper()} p. {p['printed_page']} (pdf p-{p['pdf_page']})] ---"
                block = f"{hdr}\n{body}"
                parts.append(block)
                used_chars += len(block)

            if retrieved["graph_notes"] and (rules_char_budget - used_chars) > 600:
                gn_lines = [
                    f"- [{g['book_id'].upper()} | {g['relation']}] **{g['title']}**: {g['snippet']}"
                    for g in retrieved["graph_notes"][:3]
                ]
                parts.append("--- [LINKED GRAPH CONTEXT] ---\n" + "\n".join(gn_lines))

            rules_block = (
                f"=== RULEBOOK CONTEXT ({len(used_pages)} full pages, sorted in reading order) ===\n"
                + "\n\n".join(parts)
            )

    slot_usage["rules"] = {
        "chars": len(rules_block),
        "budget_chars": rules_char_budget,
        "pages_used": round(len(rules_block) / float(PAGE_CHARS), 2),
        "budget_pages": float(max_pages),
    }

    # 4. Final Grounded Synthesis Call (`num_ctx=16384`, `think=False`)
    final_prompt_parts = [sys_prompt, rules_block]
    if slots_block:
        final_prompt_parts.append(slots_block)
    final_prompt_parts.append(
        f"=== CURRENT USER QUESTION (Intent Mode: {intent_mode}) ===\n{user_q}\n\n"
        "Respond clearly in Markdown with `[BOOK p. N]` citations where applicable."
    )
    final_prompt = "\n\n".join(final_prompt_parts)

    stats_before = dict(llm_client.stats)
    reply = llm_client.chat(
        model,
        final_prompt,
        temperature=0.15,
        num_ctx=16384,
        num_predict=1400,
        think=False,
    ).strip()

    prompt_toks = llm_client.stats.get("prompt_tokens", 0) - stats_before.get("prompt_tokens", 0)
    eval_toks = llm_client.stats.get("eval_tokens", 0) - stats_before.get("eval_tokens", 0)

    sources_out = [
        {
            "book_id": p["book_id"],
            "pdf_page": p["pdf_page"],
            "printed_page": p["printed_page"],
            "label": f"{p['book_id'].upper()} p. {p['printed_page']}",
            "score": p["score"],
            "reasons": p["reasons"],
            "titles": p["titles"],
            "chars": p["chars"],
            "reader_url": p["reader_url"],
            "studio_url": p["studio_url"],
            "snippet": p["snippet"],
        }
        for p in used_pages
    ]

    # Slim focused_blocks for JSON payload (omit giant full markdown body in telemetry)
    pyramid_trace_out = {
        "used_pyramid": pyramid_trace.get("used_pyramid", False),
        "book_map_hits": pyramid_trace.get("book_map_hits") or [],
        "books": pyramid_trace.get("books") or [],
        "chapters": [
            {k: v for k, v in c.items() if k != "summary"} | {"summary": (c.get("summary") or "")[:200]}
            for c in (pyramid_trace.get("chapters") or [])
        ],
        "sections": [
            {k: v for k, v in s.items() if k != "summary"} | {"summary": (s.get("summary") or "")[:180]}
            for s in (pyramid_trace.get("sections") or [])
        ],
        "focused_blocks": [
            {
                "id": b.get("id"),
                "book_id": b.get("book_id"),
                "node_type": b.get("node_type"),
                "title": b.get("title"),
                "score": b.get("score"),
                "printed_pages": b.get("printed_pages") or [],
                "pdf_pages": b.get("pdf_pages") or [],
                "compare_entity": b.get("compare_entity"),
                "table_intent": b.get("table_intent"),
                "excerpt": (b.get("content_markdown") or "")[:200].replace("\n", " "),
            }
            for b in (pyramid_trace.get("focused_blocks") or [])[:6]
        ],
    }

    total_used_pages = round(
        sum(v["pages_used"] for v in slot_usage.values()) + (len(sys_prompt) / float(PAGE_CHARS)),
        2,
    )

    return {
        "ok": True,
        "reply_markdown": reply,
        "strategy_used": strategy_used,
        "intent": legacy_intent,
        "intent_analysis": intent_info,
        "pyramid_trace": pyramid_trace_out,
        "rewritten_query": rewritten_q,
        "sources": sources_out,
        "map_reduce_trace": map_reduce_trace,
        "history_summary": updated_summary,
        "history_compacted": did_summarize_hist,
        "indexed_books": indexed_books,
        "budget": {
            "page_chars": PAGE_CHARS,
            "total_pages_used": total_used_pages,
            "total_pages_budget": float(max_pages) + 5.0,
            "slots": slot_usage,
        },
        "stats": {
            "elapsed_s": round(time.time() - t0, 2),
            "pages_sent": len(used_pages),
            "total_candidate_pages": total_cand_pages,
            "prompt_chars": len(final_prompt),
            "prompt_tokens": prompt_toks,
            "eval_tokens": eval_toks,
            "model": model,
        },
    }
