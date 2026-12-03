"""
Engine 2 Bridge — Grounded Multi-Shot Rules & Campaign Chat (`src/rules_chat.py`).

Explicit 10-Page Context Budget for Local `gemma4` (`num_ctx=16384`, `think=False`):
  - 5 pages (~19,000 chars): Rules / Content Context (768-d Vector + FTS5 + Graph + +/-1 seam pages,
                             automatically switching to Map-Reduce when broad hits span >5 pages!)
  - 1 page  (~3,800 chars):  DM / Session Plan (optional)
  - 1 page  (~3,800 chars):  Journey Narrative / Campaign Log (optional)
  - 1 page  (~3,800 chars):  Character Profile / Party Sheet (optional)
  - 1 page  (~3,800 chars):  Immediate Chat History (recent verbatim turns + auto-summarized ephemeral older chat)
  - 1 page  (~3,800 chars):  System Prompt & Output Headroom

Split-Host Hard Rule:
  - 127.0.0.1:11434 -> 768-d `nomic-embed-text` retrieval via `RulesKnowledgeBase`
  - 192.168.0.9:11434 -> `gemma4:latest` (`think=False`) chat / query rewrite / Map-Reduce
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional

from src.book_cursor import OllamaClient

PAGE_CHARS = 3800  # ~1 dense printed AD&D 1e page (~950 tokens)
SLOT_BUDGETS_PAGES = {
    "rules": 5.0,
    "plan": 1.0,
    "narrative": 1.0,
    "character": 1.0,
    "history": 1.0,
    "system_out": 1.0,
}

_LIST_INTENT_RE = re.compile(
    r"\b(list|all|every|what are (?:my|the)|which spells|spells available|summarize all|overview of|compare all|index of)\b",
    re.I,
)
_FOLLOWUP_CUE_RE = re.compile(
    r"\b(it|its|that|this|those|these|them|the first|the second|the third|more about|tell me more|drill down|details on|how does that|what about|elaborate)\b",
    re.I,
)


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
      - If older turns exist and push total chars past `max_chars`, summarizes older turns into
        `ephemeral_summary` (updating `existing_summary`) so nothing silently overflows `num_ctx`!
    Returns `(updated_summary, recent_messages_for_prompt, did_summarize)`.
    """
    prior = [m for m in messages[:-1] if (m.get("content") or "").strip()]
    if not prior:
        return existing_summary.strip(), [], False

    def _msg_chars(ms: list[dict[str, str]]) -> int:
        return sum(len(m.get("content") or "") + 16 for m in ms)

    summary = (existing_summary or "").strip()
    if len(summary) + _msg_chars(prior) <= max_chars:
        return summary, prior, False

    # Split into older turns to compress + recent turns to keep verbatim
    keep_n = min(len(prior), max(2, keep_recent_turns))
    older = prior[:-keep_n]
    recent = prior[-keep_n:]

    # Trim individual very long assistant messages in recent history if needed so recent fits in 65% of budget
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
            # Deterministic extractive fallback when offline or LLM skipped
            bullets = [f"- {m.get('role','user')}: {(m.get('content') or '').strip().splitlines()[0][:140]}" for m in older[-6:]]
            merged = ((summary + "\n") if summary else "") + "\n".join(bullets)
            summary = _trim_to_budget(merged, sum_budget)
            did_sum = True

    return summary, trimmed_recent, did_sum


# ======================================================================
# 2. Multi-Shot Follow-Up Query Rewriter
# ======================================================================
def rewrite_followup_query(
    user_query: str,
    recent_messages: list[dict[str, str]],
    history_summary: str,
    character_profile: str,
    llm_client: Optional[OllamaClient],
    model: str,
) -> tuple[str, str]:
    """
    Resolves follow-up pronouns / context ("tell me about the second one", "I cast magic missile")
    into a standalone search query + classifies intent (`list_overview` | `detail_lookup`).
    """
    q = (user_query or "").strip()
    intent = "list_overview" if _LIST_INTENT_RE.search(q) else "detail_lookup"

    # Skip LLM rewrite on standalone Turn 1 queries unless they reference character ("my spells") with a character profile
    needs_rewrite = bool(recent_messages) and (
        bool(_FOLLOWUP_CUE_RE.search(q)) or len(q.split()) <= 6
    )
    if not needs_rewrite and ("my " in q.lower() and (character_profile or "").strip()):
        needs_rewrite = True

    if not needs_rewrite or llm_client is None or not llm_client.is_reachable():
        return q, intent

    hist_ctx = "\n".join(
        f"{m.get('role','user').upper()}: {_trim_to_budget(m.get('content') or '', 280)}"
        for m in recent_messages[-4:]
    )
    prompt = (
        "Rewrite the user's latest D&D 1e question into a self-contained search query for a rulebook "
        "vector & graph search engine. Resolve pronouns ('it', 'that spell', 'my level 4 cleric spells') "
        "using the recent conversation or character profile. Return ONLY strict JSON:\n"
        '{"search_query": "...", "intent": "list_overview" or "detail_lookup"}\n\n'
        + (f"CHARACTER PROFILE:\n{_trim_to_budget(character_profile, 600)}\n\n" if (character_profile or "").strip() else "")
        + (f"SUMMARY:\n{_trim_to_budget(history_summary, 400)}\n\n" if history_summary else "")
        + (f"RECENT CHAT:\n{hist_ctx}\n\n" if hist_ctx else "")
        + f"LATEST USER QUESTION:\n{q}"
    )
    try:
        raw = llm_client.chat(
            model,
            prompt,
            temperature=0.0,
            num_ctx=4096,
            num_predict=120,
            json_mode=True,
            think=False,
        )
        m = re.search(r"\{.*\}", raw or "", re.S)
        if m:
            obj = json.loads(m.group(0))
            rq = str(obj.get("search_query") or "").strip()
            ri = str(obj.get("intent") or intent).strip()
            if rq and len(rq) >= 3:
                return rq, ("list_overview" if ri == "list_overview" else "detail_lookup")
    except Exception:
        pass
    return q, intent


# ======================================================================
# 3. Hybrid 768-d + Graph + Summary Pyramid Page-Window Hydration
# ======================================================================
def gather_page_candidates(
    query: str,
    kb: Any,
    workspace_dir: Path,
    *,
    book_ids: Optional[list[str]] = None,
    max_candidates: int = 14,
    expand_seams: bool = True,
) -> dict[str, Any]:
    """
    Combines:
      1. `mode='drill_down'` (Level 1/2/3 Map-Reduce summary pyramid -> locates whole sections/chapters)
      2. `mode='fast'` (`top_k=14`, `expand_graph=True` -> exact spells, tables, rules + 1-hop graph neighbors)
    Groups hits into ranked `(book_id, pdf_page)` full-page candidates, expanding +/-1 adjacent seam
    pages when a top hit's section/table spans across a page break!
    """
    target_books = [b.strip().lower() for b in (book_ids or []) if b and b.strip()]
    single_book = target_books[0] if len(target_books) == 1 else None

    fast_hits = kb.search_rules(query, book_id=single_book, top_k=14, expand_graph=True, mode="fast")
    drill_hits = kb.search_rules(query, book_id=single_book, top_k=4, expand_graph=True, mode="drill_down")

    if len(target_books) > 1:
        allowed = set(target_books)
        fast_hits = [h for h in fast_hits if (h.get("book_id") or "").lower() in allowed]
        drill_hits = [h for h in drill_hits if (h.get("book_id") or "").lower() in allowed]

    # Aggregate relevance score per (book_id, pdf_page)
    page_scores: dict[tuple[str, int], dict[str, Any]] = {}
    graph_notes: list[dict[str, Any]] = []
    seen_graph_ids: set[str] = set()

    def _add_page(bid: str, pdf_p: int, score: float, reason: str, title: str = "", node_type: str = "") -> None:
        if not bid or pdf_p <= 0:
            return
        key = (bid, int(pdf_p))
        cur = page_scores.get(key)
        if cur is None:
            page_scores[key] = {
                "book_id": bid,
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
        cit = hit.get("citation") or {}
        out: list[int] = []
        if isinstance(cit.get("pdf_pages"), list):
            for p in cit["pdf_pages"]:
                if isinstance(p, int) and p > 0:
                    out.append(p)
        if isinstance(cit.get("pdf_page"), int) and cit["pdf_page"] > 0:
            out.append(cit["pdf_page"])
        if not out:
            # Fallback to printed pages if pdf_pages absent
            for p in hit.get("pages") or []:
                if isinstance(p, int) and p > 0:
                    out.append(p)
        return sorted(set(out))

    for rank, h in enumerate(fast_hits):
        bid = (h.get("book_id") or "").lower()
        sc = float(h.get("score") or 0.5)
        for p in _extract_pdf_pages(h):
            _add_page(bid, p, sc, f"768d_hit#{rank + 1}", h.get("title") or "", h.get("node_type") or "")
        # 1-hop graph neighbors (`RELATES_TO`, `SEE_ALSO`, `CROSS_BOOK_REF`, `NEXT_IN_CHAPTER`)
        for nb in (h.get("graph_neighbors") or [])[:4]:
            nb_id = nb.get("id") or ""
            nb_bid = (nb.get("book_id") or bid).lower()
            if len(target_books) > 1 and nb_bid not in set(target_books):
                continue
            nb_rel = nb.get("relation") or "GRAPH"
            nb_pages = _extract_pdf_pages(nb)
            for p in nb_pages[:2]:
                _add_page(nb_bid, p, sc * 0.45, f"graph:{nb_rel}", nb.get("title") or "", nb.get("node_type") or "")
            if nb_id and nb_id not in seen_graph_ids and nb.get("node_type") in ("table", "glossary_term", "rule"):
                seen_graph_ids.add(nb_id)
                graph_notes.append({
                    "id": nb_id,
                    "book_id": nb_bid,
                    "title": nb.get("title") or nb_id,
                    "relation": nb_rel,
                    "snippet": (nb.get("content_markdown") or "")[:500],
                })

    for rank, h in enumerate(drill_hits):
        bid = (h.get("book_id") or "").lower()
        sc = float(h.get("score") or 0.45)
        # Summary nodes list all pages in the section/chapter!
        for p in _extract_pdf_pages(h)[:6]:
            _add_page(bid, p, sc * 0.7, f"summary_pyramid#{rank + 1}", h.get("title") or "", h.get("node_type") or "")
        for leaf in (h.get("drill_down_leaves") or [])[:5]:
            for p in _extract_pdf_pages(leaf)[:2]:
                _add_page(bid, p, sc * 0.65, "pyramid_leaf", leaf.get("title") or "", leaf.get("node_type") or "")

    ranked = sorted(page_scores.values(), key=lambda x: (-x["score"], x["book_id"], x["pdf_page"]))

    # Optional +/-1 adjacent seam expansion for the top 2 anchor pages (tables/lists spanning page breaks!)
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
        "fast_hit_count": len(fast_hits),
        "drill_hit_count": len(drill_hits),
    }


# ======================================================================
# 4. Grounded Synthesis & Automatic Map-Reduce Orchestrator
# ======================================================================
def _build_grounding_system_prompt(indexed_books: list[str]) -> str:
    books_str = ", ".join(b.upper() for b in indexed_books) if indexed_books else "none"
    return (
        "You are the gygAIx AD&D 1st Edition Rules & Campaign Assistant.\n"
        f"Currently indexed rulebooks in this library: [{books_str}].\n"
        "STRICT GROUNDING RULES:\n"
        "1. Answer ONLY from the provided RULEBOOK CONTEXT pages and campaign slots below.\n"
        "2. Cite every specific rule, spell, table value, dice roll, or cost inline as `[BOOK p. N]` "
        "(using the printed page number shown in each page header, e.g., `[DMG p. 32]`, `[PH p. 51]`).\n"
        "3. Quote exact dice, ranges, durations, gp costs, and table rows faithfully — NEVER invent or extrapolate AD&D numbers.\n"
        "4. If the user asks about a rule/spell/class table that lives in a book NOT yet indexed "
        "(e.g., Players Handbook spells when only DMG is indexed), say so clearly and share whatever related commentary IS in the provided pages.\n"
        "5. Use clean GitHub-Flavored Markdown (bullet lists, bold headings, clean tables where helpful)."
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
    Executes one full grounded multi-shot chat turn under the strict 10-page context budget:
      5p Rules + 1p Plan + 1p Narrative + 1p Character + 1p History + 1p System/Output.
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

    # 2. Multi-shot follow-up query rewrite + intent detection
    rewritten_q, intent = rewrite_followup_query(
        user_q,
        recent_msgs,
        updated_summary,
        character_text,
        llm_client,
        model=model,
    )

    # 3. Hybrid 768-d + Graph + Summary Pyramid Page-Window Retrieval
    indexed_books = _get_indexed_books(kb)
    retrieved = gather_page_candidates(
        rewritten_q,
        kb,
        workspace_dir,
        book_ids=book_ids,
        max_candidates=14,
        expand_seams=True,
    )
    cand_pages = retrieved["pages"]

    # Decide Direct (<= max_pages) vs Map-Reduce (broad multi-page queries spanning > max_pages)
    if mode == "map_reduce":
        use_map_reduce = len(cand_pages) > max_pages
    elif mode == "direct":
        use_map_reduce = False
    else:
        # Auto: engage Map-Reduce when intent is enumerative/list AND relevant pages exceed max_pages
        use_map_reduce = (intent == "list_overview") and (len(cand_pages) > max_pages)

    slots_block, slot_usage = _assemble_campaign_slots_block(
        plan_text=plan_text,
        narrative_text=narrative_text,
        character_text=character_text,
        history_summary=updated_summary,
        recent_messages=recent_msgs,
    )
    sys_prompt = _build_grounding_system_prompt(indexed_books)
    map_reduce_trace: list[dict[str, Any]] = []
    used_pages: list[dict[str, Any]] = []
    strategy_used = "direct_pages"

    if not cand_pages:
        rules_block = (
            "=== RULEBOOK CONTEXT (0 MATCHING PAGES) ===\n"
            f"No pages matched '{rewritten_q}' in indexed books ({', '.join(indexed_books) or 'none'})."
        )
        strategy_used = "no_hits"
    elif use_map_reduce:
        # MAP-REDUCE PATH: scan up to 12 pages in 3-page slices -> extract facts -> reduce cleanly!
        strategy_used = "map_reduce"
        scan_pages = cand_pages[:12]
        used_pages = scan_pages
        batch_size = 3
        mapped_chunks: list[str] = []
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
                "Extract ONLY the facts, spell names, table entries, rules, or numbers from the pages below "
                "that help answer the question. Keep it concise (<= 180 words) and cite `[BOOK p. N]` on every bullet. "
                "If nothing in these pages is relevant, reply `NONE`.\n\n"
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

        combined_maps = "\n\n".join(mapped_chunks) if mapped_chunks else "No relevant entries found across scanned pages."
        rules_block = (
            f"=== MAP-REDUCE RULEBOOK EXTRACTS ({len(scan_pages)} pages scanned in {len(map_reduce_trace)} batches) ===\n"
            f"{_trim_to_budget(combined_maps, rules_char_budget)}"
        )
    else:
        # DIRECT PATH: pack up to `max_pages` full canonical pages inside the 5-page rules budget!
        strategy_used = "direct_pages"
        selected = cand_pages[:max_pages]
        # Order selected pages cleanly by (book_id, pdf_page) so multi-page sections read naturally!
        selected_ordered = sorted(selected, key=lambda p: (p["book_id"], p["pdf_page"]))
        used_pages = selected_ordered
        per_page_cap = max(2400, rules_char_budget // max(1, len(selected_ordered)))
        parts: list[str] = []
        used_chars = 0
        for p in selected_ordered:
            rem = max(0, rules_char_budget - used_chars)
            if rem < 400:
                break
            body = _trim_to_budget(p["markdown"], min(per_page_cap + 600, rem))
            hdr = f"--- [{p['book_id'].upper()} p. {p['printed_page']} (pdf p-{p['pdf_page']})] ---"
            block = f"{hdr}\n{body}"
            parts.append(block)
            used_chars += len(block)

        # Append any compact graph-linked notes/tables from outside these pages if budget allows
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
        f"=== CURRENT USER QUESTION ===\n{user_q}\n\n"
        "Respond clearly in Markdown with `[BOOK p. N]` citations. "
        + (
            "Since this was a broad multi-page listing, offer a brief 1-line hint at the end inviting the user to ask about any specific entry for full verbatim drill-down."
            if strategy_used == "map_reduce"
            else ""
        )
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

    total_used_pages = round(
        sum(v["pages_used"] for v in slot_usage.values()) + (len(sys_prompt) / float(PAGE_CHARS)),
        2,
    )

    return {
        "ok": True,
        "reply_markdown": reply,
        "strategy_used": strategy_used,
        "intent": intent,
        "rewritten_query": rewritten_q,
        "sources": sources_out,
        "map_reduce_trace": map_reduce_trace,
        "history_summary": updated_summary,
        "history_compacted": did_summarize_hist,
        "indexed_books": indexed_books,
        "budget": {
            "page_chars": PAGE_CHARS,
            "total_pages_used": total_used_pages,
            "total_pages_budget": float(max_pages) + 5.0,  # rules + plan + narrative + character + history + system/out
            "slots": slot_usage,
        },
        "stats": {
            "elapsed_s": round(time.time() - t0, 2),
            "pages_sent": len(used_pages),
            "total_candidate_pages": retrieved["total_candidate_pages"],
            "prompt_chars": len(final_prompt),
            "prompt_tokens": prompt_toks,
            "eval_tokens": eval_toks,
            "model": model,
        },
    }
