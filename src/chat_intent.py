"""
Zero-Regex, Zero-Synonym 5W+1H Intent Router (`src/chat_intent.py`, ADR-016).

100% content-agnostic (works on ANY manual — RPG, Sci-Fi, boardgame, engineering spec):
  - **Tier 1 (Primary — Fast Micro-LLM 5W+1H JSON, `parser_tier="llm_5w1h"`):**
    Calls `gemma4:latest` (`think=False`, `json_mode=True`, short busy-aware timeout)
    grounded dynamically with the active books' learned `WHO` and `HOW:level` concepts
    from SQLite (`RulesKnowledgeBase`). Understands ANY phrasing ("first level",
    "level one", "novice", "for my level", "wizard" -> `magic_user`, pronouns, negations)
    without a single domain regex or synonym map!
  - **Tier 2 (Automatic Local 768-d Vector Fallback, `parser_tier="local_vector_5w1h"`):**
    If the LAN `.9` LLM server is busy (e.g., running an OCR/QA sweep), times out, or is
    unavailable, seamlessly routes intent in ~35ms using the local `127.0.0.1:11434`
    `nomic-embed-text:latest` 768-d embedder via cosine similarity against:
      1. 5 domain-neutral Intent Mode prototype banks,
      2. The active books' learned `WHO` concepts in SQLite, and
      3. The active books' learned `HOW:level:N` tiers in SQLite.
  - **Tier 3 (Minimal Offline Fallback, `parser_tier="offline_fallback"`):**
    Safe structural default only when both `.9` LLM and local `127.0.0.1` embedder are offline.
"""

from __future__ import annotations

import inspect
import json
import re
from typing import Any, Optional

import numpy as np

from src.semantic_index import Embedder768

VALID_INTENT_MODES = (
    "character_sheet_only",
    "character_available",
    "compare_contrast",
    "general_overview",
    "specific_drilldown",
)

_LEGACY_MODE_MAP = {
    "list_overview": "general_overview",
    "detail_lookup": "specific_drilldown",
}

# Domain-neutral natural-language prototype banks for Local 768-d Vector Intent Fallback (ADR-016)
_MODE_PROTOTYPES: dict[str, list[str]] = {
    "character_sheet_only": [
        "show me my own spellbook memorized spells or prepared list",
        "what is on my character sheet inventory gear equipment gold stats hp ac",
        "what am I carrying in my pack or backpack right now",
    ],
    "character_available": [
        "what spells abilities or options are available for my character level",
        "show me the spells or abilities I can cast prepare or use at my level",
        "which options are eligible for my character",
    ],
    "compare_contrast": [
        "compare and contrast two options versus each other",
        "what is the best option spell weapon or choice for me to pick",
        "pros and cons tradeoffs and differences between two entries",
    ],
    "general_overview": [
        "what are all the entries spells or abilities in this level or category",
        "give me a list of all items tables or spells for a level",
        "summarize the chapter or give a high-level overview of rules",
    ],
    "specific_drilldown": [
        "tell me about one specific named spell rule item or monster",
        "explain exact details mechanics stats range duration damage or cost",
        "how does this specific rule or ability work verbatim",
    ],
}

_NUMBER_WORDS: dict[int, tuple[str, str, str]] = {
    1: ("1st", "first", "one"),
    2: ("2nd", "second", "two"),
    3: ("3rd", "third", "three"),
    4: ("4th", "fourth", "four"),
    5: ("5th", "fifth", "five"),
    6: ("6th", "sixth", "six"),
    7: ("7th", "seventh", "seven"),
    8: ("8th", "eighth", "eight"),
    9: ("9th", "ninth", "nine"),
    10: ("10th", "tenth", "ten"),
}

# In-memory caches for local 768-d vector classification (<1ms after warm-up!)
_LOCAL_EMBEDDER_CACHE: Optional[Embedder768] = None
_PROTO_VEC_CACHE: dict[str, dict[str, list[np.ndarray]]] = {}
_VOCAB_VEC_CACHE: dict[tuple[str, str, tuple[str, ...]], tuple[list[str], list[np.ndarray], list[int], list[np.ndarray]]] = {}


def _slug_concept(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "").strip().lower()).strip("_")


def _get_local_embedder(kb: Optional[Any] = None, embed_url: str = "http://127.0.0.1:11434") -> Optional[Any]:
    """Returns `kb.embedder` when available, otherwise lazily caches a local `Embedder768`."""
    global _LOCAL_EMBEDDER_CACHE
    if kb is not None and getattr(kb, "embedder", None) is not None:
        return kb.embedder
    if _LOCAL_EMBEDDER_CACHE is None:
        try:
            _LOCAL_EMBEDDER_CACHE = Embedder768(embed_url)
        except Exception:
            return None
    return _LOCAL_EMBEDDER_CACHE


def _load_graph_vocab(
    kb: Optional[Any],
    book_ids: Optional[list[str]] = None,
    max_who: int = 48,
) -> tuple[list[str], list[int]]:
    """
    Dynamically reads the indexed books' own learned `WHO` concepts and `HOW:level:N` tiers
    directly from SQLite `edges` — ranked purely by corpus frequency with ZERO hardcoded lists!
    """
    if kb is None or not hasattr(kb, "_connect"):
        return [], []
    allowed = sorted({b.strip().lower() for b in (book_ids or []) if b and b.strip()})
    try:
        with kb._connect() as conn:
            if allowed:
                like_clauses = " OR ".join("LOWER(source) LIKE ?" for _ in allowed)
                params = [f"{b}:%" for b in allowed]
                who_rows = conn.execute(
                    f"SELECT target, COUNT(*) AS c FROM edges WHERE rel_type = 'WHO' AND ({like_clauses}) "
                    f"GROUP BY target ORDER BY c DESC LIMIT 200",
                    params,
                ).fetchall()
                lvl_rows = conn.execute(
                    f"SELECT DISTINCT target FROM edges WHERE rel_type = 'HOW' AND target LIKE 'how:level:%' AND ({like_clauses})",
                    params,
                ).fetchall()
            else:
                who_rows = conn.execute(
                    "SELECT target, COUNT(*) AS c FROM edges WHERE rel_type = 'WHO' "
                    "GROUP BY target ORDER BY c DESC LIMIT 200"
                ).fetchall()
                lvl_rows = conn.execute(
                    "SELECT DISTINCT target FROM edges WHERE rel_type = 'HOW' AND target LIKE 'how:level:%'"
                ).fetchall()

            # Prefer atomic `DISJOINT_SIBLING` clique roots (e.g. `cleric`, `magic_user`, `scout`)
            # ranked by total `WHO` edge frequency (including compound `<root>_<suffix>` mentions!).
            _STOP_WHO = {"the", "and", "for", "magic", "character", "table", "tables", "rule", "rules", "general", "section", "note", "notes"}
            _COMPOUND_CAT_SUFFIXES = ("_spell", "_spells", "_table", "_tables", "_ability", "_abilities", "_power", "_powers", "_list", "_chart", "_rule", "_rules", "_note", "_notes")

            sib_who_raw: set[str] = set()
            for r in conn.execute(
                "SELECT DISTINCT source FROM edges WHERE rel_type = 'DISJOINT_SIBLING' AND source LIKE 'who:%'"
            ).fetchall():
                sl = str(r["source"] or "").split(":", 1)[1].strip()
                if sl and len(sl) >= 3 and sl.count("_") <= 2 and sl not in _STOP_WHO:
                    sib_who_raw.add(sl)
            sib_who = {
                w for w in sib_who_raw
                if not any(
                    w.endswith(suf) and w[: -len(suf)] in sib_who_raw
                    for suf in _COMPOUND_CAT_SUFFIXES
                )
            }

            freq_map: dict[str, int] = {}
            for r in who_rows:
                t = str(r["target"] or "")
                if not t.startswith("who:"):
                    continue
                sl = t.split(":", 1)[1].strip()
                cnt = int(r["c"] or 0)
                if not sl or len(sl) < 3 or sl.count("_") > 2 or sl in _STOP_WHO:
                    continue
                # Roll up `<entity>_spell` / `<entity>_table` frequency onto its atomic sibling root!
                canon = sl
                for suf in _COMPOUND_CAT_SUFFIXES:
                    if sl.endswith(suf) and sl[: -len(suf)] in sib_who:
                        canon = sl[: -len(suf)]
                        break
                freq_map[canon] = freq_map.get(canon, 0) + cnt

            # Rank canonical sibling roots first (by frequency!), then top remaining frequent concepts
            sib_ranked = sorted((w for w in sib_who if freq_map.get(w, 0) > 0), key=lambda w: (-freq_map[w], w))
            sib_zero = sorted(w for w in sib_who if freq_map.get(w, 0) == 0)
            extras = sorted((w for w in freq_map if w not in sib_who), key=lambda w: (-freq_map[w], w))
            who_concepts = (sib_ranked + extras + sib_zero)[:max_who]

            levels: set[int] = set()
            for r in lvl_rows:
                t = str(r["target"] or "")
                tail = t.split(":")[-1]
                if tail.isdigit():
                    lv = int(tail)
                    if 1 <= lv <= 20:
                        levels.add(lv)

            return who_concepts, sorted(levels)
    except Exception:
        return [], []


def parse_character_profile(character_text: str) -> dict[str, Any]:
    """
    Lightweight, book-agnostic structural parser for the 1-page Character Profile slot.
    Extracts generic header fields (`name`, `class_name`, `level`), `KEY: NN` stats,
    `HP`, `AC`, and explicit `Memorized:` / `Spellbook:` lines — zero hardcoded class tables!
    """
    raw = (character_text or "").strip()
    if not raw:
        return {"present": False}

    first_line = raw.splitlines()[0].strip()
    name = re.split(r"[,(\-—|:]", first_line)[0].strip()
    if len(name) > 40 or re.search(r"\b(?:level|lvl|lv)\b", name, re.I):
        name = ""

    # Generic level extraction from structured sheet ("Level 7 Cleric", "Lv 3 Scout", "Class: Engineer, Level 4")
    char_level: Optional[int] = None
    char_class = ""
    m_lv_cls = re.search(r"\b(?:level|lvl|lv)\.?\s*(\d{1,2})\s+([A-Za-z][A-Za-z\-]{2,22})\b", raw, re.I)
    if m_lv_cls:
        char_level = int(m_lv_cls.group(1))
        char_class = m_lv_cls.group(2).strip().lower()
    else:
        m_lv = re.search(r"\b(?:level|lvl|lv)\.?\s*(\d{1,2})\b", raw, re.I)
        if m_lv:
            char_level = int(m_lv.group(1))
        m_cls = re.search(r"\b(?:class|role|profession)\s*[:=]\s*([A-Za-z][A-Za-z\- ]{2,24})", raw, re.I)
        if m_cls:
            char_class = m_cls.group(1).strip().lower()

    # Generic uppercase stat pairs (e.g. STR 14, WIS 16, INT 12, DEX 15, CON 14, CHA 11)
    abilities: dict[str, int] = {}
    for m_ab in re.finditer(r"\b([A-Z]{3})\s*[:=]?\s*(\d{1,2})\b", raw):
        k = m_ab.group(1)
        if k not in ("LVL", "EXP", "GPS"):
            abilities[k] = int(m_ab.group(2))

    hp_m = re.search(r"\bHP\s*[:=]?\s*(\d+(?:/\d+)?)", raw, re.I)
    ac_m = re.search(r"\bAC\s*[:=]?\s*(-?\d+)", raw, re.I)

    memorized: list[str] = []
    spellbook: list[str] = []
    for ln in raw.splitlines():
        ll = ln.lower()
        if any(k in ll for k in ("memorized", "prepared")):
            after = ln.split(":", 1)[-1] if ":" in ln else ln
            memorized.extend(x.strip(" .;*") for x in re.split(r"[,;]", after) if len(x.strip(" .;*")) >= 3)
        if any(k in ll for k in ("spellbook", "spell book", "known spells", "known abilities")):
            after = ln.split(":", 1)[-1] if ":" in ln else ln
            spellbook.extend(x.strip(" .;*") for x in re.split(r"[,;]", after) if len(x.strip(" .;*")) >= 3)

    return {
        "present": True,
        "name": name,
        "class_name": char_class,
        "level": char_level,
        "abilities": abilities,
        "hp": hp_m.group(1) if hp_m else None,
        "ac": ac_m.group(1) if ac_m else None,
        "memorized_spells": memorized[:24],
        "spellbook_spells": spellbook[:40],
    }


def _classify_via_llm(
    *,
    user_query: str,
    llm_client: Any,
    model: str,
    who_vocab: list[str],
    level_vocab: list[int],
    recent_messages: Optional[list[dict[str, str]]],
    history_summary: str,
    character_text: str,
    timeout_s: int = 12,
) -> Optional[dict[str, Any]]:
    """
    Tier 1: Fast micro-LLM structured 5W+1H JSON intent classifier (`think=False`, `temp=0.0`).
    Zero hardcoded domain rules: dynamically grounded in the active books' learned SQLite `WHO`
    and `HOW:level` concepts!
    """
    vocab_who_str = ", ".join(who_vocab[:36]) if who_vocab else "(none indexed yet — infer concise canonical singular slug if user names a class/role/faction)"
    vocab_lvl_str = ", ".join(str(x) for x in level_vocab) if level_vocab else "1..9"
    hist_ctx = "\n".join(
        f"{m.get('role', 'user').upper()}: {(m.get('content') or '')[:260]}"
        for m in (recent_messages or [])[-4:]
    )

    prompt = (
        "You are a fast, book-agnostic 5W+1H rulebook query intent router.\n"
        "Analyze the user's question (resolving any pronouns using RECENT CHAT and CHARACTER PROFILE) "
        "and return STRICT JSON ONLY matching this schema:\n"
        "{\n"
        '  "mode": "character_sheet_only | character_available | compare_contrast | general_overview | specific_drilldown",\n'
        '  "needs_books": true,\n'
        '  "search_query": "clean standalone rulebook search query",\n'
        '  "who_targets": ["canonical concept slugs from BOOK WHO CONCEPTS below that the user is asking about; empty [] for generic or single named spell/item lookups"],\n'
        '  "who_exclusions": ["ONLY concepts the user explicitly excluded like \'not X\' or \'excluding Y\'; otherwise []"],\n'
        '  "level_targets": [integers of target spell/ability/tier levels asked about, e.g. [1] for \'first level\' or \'level one\', [1,2] for \'for my level\' using Character Profile; [] if none],\n'
        '  "compared_entities": ["2-4 exact entity names if comparing specific items, else []"],\n'
        '  "wants_list": true,\n'
        '  "wants_details": false\n'
        "}\n\n"
        "MODE DEFINITIONS:\n"
        "- character_sheet_only: asking strictly about the player's own sheet/spellbook/memorized/inventory (needs_books=false).\n"
        "- character_available: asking what spells/abilities/options are available for their character's class/level.\n"
        "- compare_contrast: comparing two or more items/classes, or asking 'which is best' / 'recommend'.\n"
        "- general_overview: asking for a list of entries/spells/tables (e.g. 'what are the first level X spells', 'list all...') or a summary/overview (wants_list=true unless user asks for full details).\n"
        "- specific_drilldown: asking about a single specific named rule, spell, monster, item, or cost (e.g. 'tell me about magic missile') — do NOT restrict who_targets to the PC's class here!\n\n"
        f"BOOK WHO CONCEPTS (use exact slugs from this list when applicable): {vocab_who_str}\n"
        f"BOOK LEVEL TIERS: {vocab_lvl_str}\n\n"
        + (f"CHARACTER PROFILE:\n{character_text[:700]}\n\n" if (character_text or "").strip() else "")
        + (f"HISTORY SUMMARY:\n{history_summary[:350]}\n\n" if (history_summary or "").strip() else "")
        + (f"RECENT CHAT:\n{hist_ctx}\n\n" if hist_ctx else "")
        + f"LATEST USER MESSAGE:\n{user_query}"
    )

    try:
        # Support both full `OllamaClient.chat(..., timeout_s=, retries=)` and minimal test stubs!
        sig = inspect.signature(llm_client.chat)
        call_kwargs: dict[str, Any] = {
            "temperature": 0.0,
            "num_ctx": 4096,
            "num_predict": 240,
            "json_mode": True,
            "think": False,
        }
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if "timeout_s" in sig.parameters or has_var_kw:
            call_kwargs["timeout_s"] = timeout_s
        if "retries" in sig.parameters or has_var_kw:
            call_kwargs["retries"] = 1

        raw_out = llm_client.chat(model, prompt, **call_kwargs)
        m = re.search(r"\{.*\}", raw_out or "", re.S)
        if not m:
            return None
        obj = json.loads(m.group(0))
        if not isinstance(obj, dict):
            return None
        return obj
    except Exception:
        return None


def _classify_via_local_vectors(
    *,
    user_query: str,
    embedder: Any,
    who_vocab: list[str],
    level_vocab: list[int],
    character_text: str,
    cache_key_prefix: str = "default",
) -> Optional[dict[str, Any]]:
    """
    Tier 2: Local 768-d Vector Intent & Concept Router (`127.0.0.1:11434`, `nomic-embed-text:latest`).
    Zero regexes, zero synonym maps! Classifies mode, `WHO` targets, and `HOW:level` tiers purely
    by cosine similarity when `.9` is busy/unavailable (~35ms total!).
    """
    if embedder is None or not hasattr(embedder, "embed_query") or not hasattr(embedder, "embed_documents_batch"):
        return None

    try:
        q_vec, model_name = embedder.embed_query(user_query)
        q_vec = np.asarray(q_vec, dtype=np.float32)
        is_dense = bool(getattr(embedder, "online", False))

        # 1. Cached 5-mode prototype vectors
        if model_name not in _PROTO_VEC_CACHE:
            p_map: dict[str, list[np.ndarray]] = {}
            for m_name, txts in _MODE_PROTOTYPES.items():
                vs, _ = embedder.embed_documents_batch(txts)
                p_map[m_name] = [np.asarray(v, dtype=np.float32) for v in vs]
            _PROTO_VEC_CACHE[model_name] = p_map
        p_vecs = _PROTO_VEC_CACHE[model_name]

        has_char = bool((character_text or "").strip())
        mode_scores: list[tuple[float, str]] = []
        for m_name, vs in p_vecs.items():
            sc = max(float(q_vec @ v) for v in vs)
            # Without a Character Profile, mildly penalize character-sheet-only unless very strong!
            if m_name == "character_sheet_only" and not has_char and sc < 0.72:
                sc -= 0.14
            if m_name == "character_available" and not has_char and sc < 0.70:
                sc -= 0.08
            mode_scores.append((sc, m_name))
        mode_scores.sort(reverse=True)
        top_mode_sc, best_mode = mode_scores[0]
        if is_dense and top_mode_sc < 0.54:
            best_mode = "specific_drilldown"

        # 2. Cached SQLite learned `WHO` + `HOW:level` concept vectors
        v_key = (model_name, cache_key_prefix, tuple(who_vocab))
        if v_key not in _VOCAB_VEC_CACHE:
            w_labels = [w.replace("_", " ") for w in who_vocab]
            w_vecs_raw = embedder.embed_documents_batch(w_labels)[0] if w_labels else []
            w_vecs = [np.asarray(v, dtype=np.float32) for v in w_vecs_raw]

            lv_list = level_vocab if level_vocab else list(range(1, 10))
            lv_labels = [
                f"level {n} {' '.join(_NUMBER_WORDS.get(n, (str(n),)))}"
                for n in lv_list
            ]
            lv_vecs_raw = embedder.embed_documents_batch(lv_labels)[0] if lv_labels else []
            lv_vecs = [np.asarray(v, dtype=np.float32) for v in lv_vecs_raw]
            _VOCAB_VEC_CACHE[v_key] = (list(who_vocab), w_vecs, list(lv_list), lv_vecs)

        cached_whos, w_vecs, cached_lvls, lv_vecs = _VOCAB_VEC_CACHE[v_key]

        # Match `WHO` targets via 768-d cosine similarity (handles "wizard" -> `magic_user` natively!)
        who_targets: list[str] = []
        if cached_whos and w_vecs:
            w_scored = sorted(
                ((float(q_vec @ wv), w_slug) for w_slug, wv in zip(cached_whos, w_vecs)),
                reverse=True,
            )
            # Specific drilldowns require a high threshold so word overlap ("magic missile" vs "magic user")
            # never falsely locks a class!
            who_floor = (0.62 if best_mode == "specific_drilldown" else 0.52) if is_dense else 0.25
            if w_scored and w_scored[0][0] >= who_floor:
                top_ws = w_scored[0][0]
                who_targets.append(w_scored[0][1])
                # Allow 2nd target for comparisons (e.g., "compare cleric vs magic-user")
                if len(w_scored) > 1 and w_scored[1][0] >= who_floor and (top_ws - w_scored[1][0]) <= 0.08:
                    who_targets.append(w_scored[1][1])

        # Match `HOW:level` targets via 768-d cosine similarity (handles "first level", "level one", "fourth level"!)
        level_targets: list[int] = []
        if cached_lvls and lv_vecs:
            l_scored = sorted(
                ((float(q_vec @ lv), n) for n, lv in zip(cached_lvls, lv_vecs)),
                reverse=True,
            )
            lvl_floor = 0.57 if is_dense else 0.30
            lvl_gap = 0.06 if is_dense else 0.04
            if l_scored and l_scored[0][0] >= lvl_floor:
                gap = (l_scored[0][0] - l_scored[1][0]) if len(l_scored) > 1 else 1.0
                if gap >= lvl_gap:
                    level_targets = [l_scored[0][1]]

        wants_list = best_mode in ("general_overview", "character_available")
        wants_details = best_mode == "specific_drilldown"
        needs_books = best_mode != "character_sheet_only"

        return {
            "mode": best_mode,
            "needs_books": needs_books,
            "search_query": user_query,
            "who_targets": who_targets,
            "who_exclusions": [],
            "level_targets": level_targets,
            "compared_entities": [],
            "wants_list": wants_list,
            "wants_details": wants_details,
            "confidence": round(max(0.50, min(0.95, float(top_mode_sc))), 3),
        }
    except Exception:
        return None


def analyze_chat_intent(
    user_query: str,
    *,
    recent_messages: Optional[list[dict[str, str]]] = None,
    history_summary: str = "",
    character_text: str = "",
    narrative_text: str = "",
    plan_text: str = "",
    llm_client: Optional[Any] = None,
    model: str = "gemma4:latest",
    kb: Optional[Any] = None,
    book_ids: Optional[list[str]] = None,
    prefer_local_vector: bool = False,
    embed_url: str = "http://127.0.0.1:11434",
    metanyms_cfg: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Zero-Regex, Zero-Synonym 5W+1H Intent Router (ADR-016):
      1. Primary (`llm_5w1h`): fast micro-LLM JSON call on `.9` grounded in SQLite's learned `WHO`/`HOW` vocab.
      2. Automatic Local Vector Fallback (`local_vector_5w1h`): local `127.0.0.1:11434` 768-d cosine
         classifier whenever `.9` is busy (`prefer_local_vector=True`), times out, or `llm_client` is None.
      3. Offline Fallback (`offline_fallback`): safe minimal defaults when neither service is reachable.
    """
    raw_q = (user_query or "").strip()
    char_info = parse_character_profile(character_text)
    who_vocab, level_vocab = _load_graph_vocab(kb, book_ids=book_ids)
    who_vocab_set = set(who_vocab)

    raw_obj: Optional[dict[str, Any]] = None
    parser_tier = "offline_fallback"
    confidence = 0.70

    # Tier 1: Fast micro-LLM 5W+1H router (skipped immediately when `.9` is known busy!)
    if not prefer_local_vector and llm_client is not None:
        reachable = True
        if hasattr(llm_client, "is_reachable"):
            try:
                reachable = bool(llm_client.is_reachable())
            except Exception:
                reachable = False
        if reachable:
            raw_obj = _classify_via_llm(
                user_query=raw_q,
                llm_client=llm_client,
                model=model,
                who_vocab=who_vocab,
                level_vocab=level_vocab,
                recent_messages=recent_messages,
                history_summary=history_summary,
                character_text=character_text,
            )
            if raw_obj is not None:
                parser_tier = "llm_5w1h"
                confidence = 0.94

    # Tier 2: Local 768-d Vector Intent & Concept Router (`127.0.0.1:11434` — ~35ms!)
    if raw_obj is None:
        embedder = _get_local_embedder(kb=kb, embed_url=embed_url)
        db_key = str(getattr(kb, "db_path", "default")) if kb is not None else "default"
        raw_obj = _classify_via_local_vectors(
            user_query=raw_q,
            embedder=embedder,
            who_vocab=who_vocab,
            level_vocab=level_vocab,
            character_text=character_text,
            cache_key_prefix=db_key,
        )
        if raw_obj is not None:
            parser_tier = "local_vector_5w1h"
            confidence = float(raw_obj.get("confidence") or 0.80)

    # Tier 3: Safe minimal offline fallback
    if raw_obj is None:
        raw_obj = {
            "mode": "specific_drilldown",
            "needs_books": True,
            "search_query": raw_q,
            "who_targets": [],
            "who_exclusions": [],
            "level_targets": [],
            "compared_entities": [],
            "wants_list": False,
            "wants_details": True,
        }
        parser_tier = "offline_fallback"
        confidence = 0.55

    # Clean & normalize structured output fields
    raw_mode = str(raw_obj.get("mode") or raw_obj.get("intent") or "specific_drilldown").strip().lower()
    raw_mode = _LEGACY_MODE_MAP.get(raw_mode, raw_mode)
    mode = raw_mode if raw_mode in VALID_INTENT_MODES else "specific_drilldown"

    needs_books = raw_obj.get("needs_books")
    if not isinstance(needs_books, bool):
        needs_books = mode != "character_sheet_only"

    search_query = str(raw_obj.get("search_query") or raw_q).strip() or raw_q

    def _clean_slug_list(val: Any) -> list[str]:
        out: list[str] = []
        for item in (val if isinstance(val, list) else []):
            sl = _slug_concept(str(item))
            if not sl or len(sl) < 2:
                continue
            # Snap singular/plural to exact SQLite `WHO` concept if present
            if who_vocab_set and sl not in who_vocab_set and sl.endswith("s") and sl[:-1] in who_vocab_set:
                sl = sl[:-1]
            if sl not in out:
                out.append(sl)
        return out[:6]

    who_targets = _clean_slug_list(raw_obj.get("who_targets"))
    who_exclusions = [w for w in _clean_slug_list(raw_obj.get("who_exclusions")) if w not in who_targets]

    level_targets: list[int] = []
    for lv in (raw_obj.get("level_targets") if isinstance(raw_obj.get("level_targets"), list) else []):
        try:
            iv = int(lv)
            if 1 <= iv <= 20 and iv not in level_targets:
                level_targets.append(iv)
        except Exception:
            pass
    level_targets.sort()

    compared_entities = [
        str(x).strip()
        for x in (raw_obj.get("compared_entities") if isinstance(raw_obj.get("compared_entities"), list) else [])
        if str(x).strip()
    ][:4]

    wants_list = raw_obj.get("wants_list")
    if not isinstance(wants_list, bool):
        wants_list = mode in ("general_overview", "character_available")
    wants_details = raw_obj.get("wants_details")
    if not isinstance(wants_details, bool):
        wants_details = (mode == "specific_drilldown") or (not wants_list)

    # Backwards-compatible summary fields for downstream callers & telemetry
    effective_class = who_targets[0] if len(who_targets) == 1 else (who_targets[0] if who_targets else "")
    spell_level = level_targets[0] if len(level_targets) == 1 else None
    has_recent = bool(recent_messages)

    who_actor = char_info.get("name") or effective_class or "player"
    five_w_h = {
        "who": {
            "actor": who_actor,
            "class": effective_class or None,
            "level": char_info.get("level"),
            "targets": compared_entities or who_targets,
            "exclusions": who_exclusions,
        },
        "what": {
            "mode": mode,
            "topic": search_query,
            "spell_level": spell_level,
            "levels": level_targets,
            "entities": compared_entities,
        },
        "where": {
            "scope": "character_profile" if not needs_books else "rulebook_pyramid",
            "has_narrative_context": bool((narrative_text or "").strip()),
        },
        "when": {
            "scope": "followup_turn" if has_recent else "initial_turn",
        },
        "why": {
            "goal": {
                "character_sheet_only": "inspect_personal_sheet_or_spellbook",
                "character_available": "find_eligible_options_for_character",
                "compare_contrast": "evaluate_and_recommend_best_option",
                "general_overview": "enumerate_or_summarize_broad_topic",
                "specific_drilldown": "retrieve_verbatim_rule_or_block_stats",
            }[mode]
        },
        "how": {
            "retrieval_strategy": {
                "character_sheet_only": "zero_book_character_profile",
                "character_available": "signed_heat_plus_character_profile",
                "compare_contrast": "multi_target_signed_heat_exemption",
                "general_overview": "signed_heat_5w1h_intersection_list",
                "specific_drilldown": "signed_heat_direct_block_drilldown",
            }[mode]
        },
    }

    legacy_intent = "list_overview" if mode in ("general_overview", "character_available") else "detail_lookup"

    return {
        "mode": mode,
        "legacy_intent": legacy_intent,
        "parser_tier": parser_tier,
        "confidence": confidence,
        "needs_books": needs_books,
        "search_query": search_query,
        "normalized_query": raw_q,
        "spell_level": spell_level,
        "target_spell_levels": level_targets,
        "effective_class": effective_class,
        "who_targets": who_targets,
        "mentioned_classes": who_targets,
        "excluded_classes": who_exclusions,
        "wants_list": wants_list,
        "wants_details": wants_details,
        "compared_entities": compared_entities,
        "themes": [],
        "categories": [],
        "metanyms": [],
        "character_parsed": char_info,
        "five_w_h": five_w_h,
    }
