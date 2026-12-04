"""
Universal 5W+H, Theme/Metanym, Character-Profile & Granularity Intent Router (`src/chat_intent.py`).

Deterministic-First (Zero-LLM Tier 1 -> optional Micro-LLM Tier 2 fallback):
  1. Parses the active 1-page `character_text` slot deterministically (name, class, level,
     abilities, memorized spells, spellbook entries, equipment, and AD&D 1e max spell level).
  2. Extracts 5W+H (`who`, `what`, `where`, `when`, `why`, `how`), controlled `themes[]`,
     normalized `metanyms[]`, explicit `compared_entities[]`, and canonical `intent_mode`:
       - `character_sheet_only` : "show me my spellbook", "what is memorized", "my AC/HP/gear"
       - `character_available`  : "show me the spells available to me", "what spells can I cast"
       - `compare_contrast`     : "what is the best l4 spell for me", "compare X vs Y"
       - `general_overview`     : "give me a list of l4 spells", "summarize combat rules"
       - `specific_drilldown`   : "tell me about Cure Serious Wounds", "how much does a sage cost"
  3. Only invokes a constrained JSON micro-LLM call (`think=False`, `temp=0.0`) when a multi-turn
     follow-up has unresolved pronouns ("the first one", "compare those two", "what about it?")
     or ambiguous context that Tier 1 cannot deterministically resolve.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from src.semantic_index import _classify_categories, _classify_themes, _extract_metanyms, load_metanyms_config

# ======================================================================
# AD&D 1e Deterministic Max Spell Level Tables by Class & Character Level
# ======================================================================
_SPELLCASTER_CLASSES = (
    "cleric",
    "druid",
    "magic-user",
    "magic user",
    "mage",
    "wizard",
    "illusionist",
    "paladin",
    "ranger",
    "bard",
)

# Max castable spell level indexed by minimum character level (AD&D 1e PHB)
_MAX_SPELL_LEVEL_BY_CLASS: dict[str, list[tuple[int, int]]] = {
    "cleric": [(1, 1), (3, 2), (5, 3), (7, 4), (9, 5), (11, 6), (16, 7)],
    "druid": [(1, 1), (3, 2), (5, 3), (7, 4), (9, 5), (11, 6), (13, 7)],
    "magic-user": [(1, 1), (3, 2), (5, 3), (7, 4), (9, 5), (12, 6), (14, 7), (16, 8), (18, 9)],
    "illusionist": [(1, 1), (3, 2), (5, 3), (7, 4), (9, 5), (12, 6), (14, 7)],
    "paladin": [(9, 1), (11, 2), (13, 3), (15, 4)],
    "ranger": [(8, 1), (10, 2), (12, 3)],
}

_CLASS_CANONICAL = {
    "cleric": "cleric",
    "druid": "druid",
    "magic-user": "magic-user",
    "magic user": "magic-user",
    "m-u": "magic-user",
    "mu": "magic-user",
    "mage": "magic-user",
    "wizard": "magic-user",
    "illusionist": "illusionist",
    "fighter": "fighter",
    "paladin": "paladin",
    "ranger": "ranger",
    "thief": "thief",
    "assassin": "assassin",
    "monk": "monk",
    "bard": "bard",
}

_ALL_CLASSES_RE = re.compile(
    r"\b(magic[\-\s]?user|m-u|cleric|druid|illusionist|fighter|paladin|ranger|thief|assassin|monk|bard|mage|wizard)\b",
    re.I,
)

# Shorthand normalization ("l4", "lv4", "lvl 4", "4th level", "4th-level")
_SPELL_LEVEL_RE = re.compile(
    r"(?:\b(?:level|lvl|lv|l)\s*([1-9])\b|\b([1-9])(?:st|nd|rd|th)[\-\s]+level\b)",
    re.I,
)

# Granularity & Intent Signal Regexes (Deterministic Tier 1)
_CHAR_SHEET_ONLY_RE = re.compile(
    r"\b("
    r"(?:show|list|what(?:'s| is| are))\s+(?:me\s+)?my\s+(?:spell\s*book|spellbook|memorized|prepared|known\s+spells|character\s+sheet|sheet|stats?|inventory|equipment|gear|gold|gp|hp|hit\s*points|ac|armor\s*class|items|weapons)"
    r"|what\s+spells?\s+(?:do\s+i\s+have\s+(?:memorized|prepared|in\s+my\s+spell\s*book)|are\s+in\s+my\s+spell\s*book)"
    r"|what\s+(?:am\s+i\s+carrying|is\s+in\s+my\s+(?:pack|backpack|inventory|spell\s*book))"
    r")\b",
    re.I,
)

_ORDINAL_FORMS: dict[int, tuple[str, str]] = {
    1: ("1st", "first"),
    2: ("2nd", "second"),
    3: ("3rd", "third"),
    4: ("4th", "fourth"),
    5: ("5th", "fifth"),
    6: ("6th", "sixth"),
    7: ("7th", "seventh"),
    8: ("8th", "eighth"),
    9: ("9th", "ninth"),
}

_RIVAL_SPELLCASTER_GROUPS: dict[str, list[str]] = {
    "cleric": ["magic-user", "magic user", "wizard", "illusionist", "druid", "paladin", "ranger"],
    "druid": ["magic-user", "magic user", "wizard", "illusionist", "paladin", "ranger"],
    "magic-user": ["cleric", "druid", "illusionist", "paladin", "ranger"],
    "illusionist": ["cleric", "druid", "magic-user", "magic user", "paladin", "ranger"],
    "paladin": ["magic-user", "magic user", "wizard", "illusionist", "druid", "ranger"],
    "ranger": ["cleric", "illusionist", "paladin"],
}

_CHAR_AVAILABLE_RE = re.compile(
    r"\b("
    r"spells?\s+available(?:\s+to\s+me)?"
    r"|available\s+spells?"
    r"|(?:cleric|druid|magic[\-\s]?user|illusionist|paladin|ranger)?\s*spells?\s+(?:for|at)\s+my\s+level"
    r"|show\s+me\s+(?:the\s+|my\s+)?(?:cleric|druid|magic[\-\s]?user|illusionist|paladin|ranger)?\s*spells?\s+(?:for\s+my\s+level|at\s+my\s+level|available|i\s+can\s+(?:cast|prepare|memorize|learn))"
    r"|what(?:\s+level\s*\d+|\s+l\d+|\s+\d+(?:st|nd|rd|th)[\-\s]+level)?\s*(?:cleric|druid|magic[\-\s]?user|illusionist|paladin|ranger)?\s*spells?\s+(?:can\s+i|am\s+i\s+able\s+to|could\s+i|are\s+available)"
    r"|what\s+are\s+my(?:\s+level\s*\d+|\s+l\d+|\s+\d+(?:st|nd|rd|th)[\-\s]+level)?\s*(?:cleric|druid|magic[\-\s]?user|illusionist|paladin|ranger)?\s*spells?"
    r"|which\s+spells?\s+(?:can\s+i|are\s+available)"
    r")\b",
    re.I,
)

_DETAIL_EXPLICIT_RE = re.compile(
    r"\b(details?|full\s+description|explain|describe|how\s+does|casting\s+time|components?|duration|range|damage|saving\s+throw|verbatim)\b",
    re.I,
)

_COMPARE_CONTRAST_RE = re.compile(
    r"\b("
    r"compare(?:\s+and\s+contrast)?|contrast|versus|\bvs\.?\b|pros\s+and\s+cons|trade[\-\s]?offs?|difference\s+between"
    r"|which\s+(?:is|one\s+is|are)\s+(?:better|best|stronger|safer|more\s+useful)"
    r"|what\s+is\s+the\s+best|best\s+(?:level\s*\d+|l\d+|\d+(?:st|nd|rd|th)[\-\s]+level)?\s*(?:cleric|druid|magic[\-\s]?user|illusionist|fighter|thief)?\s*(?:spell|weapon|armor|item|choice|option|pick)"
    r"|should\s+i\s+(?:pick|take|memorize|prepare|cast|use|choose)|recommend(?:\s+a|\s+me)?"
    r")\b",
    re.I,
)

_GENERAL_OVERVIEW_RE = re.compile(
    r"\b("
    r"(?:give\s+me\s+a\s+)?list\s+(?:of|all)|list\s+all|all\s+(?:the\s+)?(?:level\s*\d+|l\d+|\d+(?:st|nd|rd|th)[\-\s]+level)?\s*(?:cleric|druid|magic[\-\s]?user|illusionist)?\s*spells?"
    r"|every\s+(?:spell|class|table|monster|hireling|rule)"
    r"|summarize|summary\s+of|overview\s+of|what\s+chapters?\s+cover|table\s+of\s+contents|index\s+of"
    r"|what\s+are\s+the\s+(?:level\s*\d+|l\d+|\d+(?:st|nd|rd|th)[\-\s]+level)?\s*(?:cleric|druid|magic[\-\s]?user|illusionist)?\s*spells?"
    r"|in\s+general|broadly|high[\-\s]level"
    r")\b",
    re.I,
)

_FOLLOWUP_PRONOUN_RE = re.compile(
    r"\b("
    r"it|its|that|this|those|these|them"
    r"|the\s+(?:first|second|third|fourth|last)\s+(?:one|two|three|spell|entry|option)"
    r"|more\s+about|tell\s+me\s+more|drill\s+down|details?\s+on|how\s+does\s+that|what\s+about|elaborate"
    r"|compare\s+(?:those|them|the\s+top|the\s+first)"
    r")\b",
    re.I,
)

_VS_SPLIT_RE = re.compile(
    r"(?:compare(?:\s+and\s+contrast)?\s+|difference\s+between\s+)?([A-Za-z][A-Za-z0-9'\- ]{2,42}?)\s+(?:vs\.?|versus|and|or)\s+([A-Za-z][A-Za-z0-9'\- ]{2,42})(?:[?!.]|$)",
    re.I,
)


def _normalize_shorthand(text: str) -> str:
    """Expands common tabletop shorthand (`l4`, `lv4`, `lvl 4`, `4th level`, `m-u`) for cleaner search."""
    s = (text or "").strip()
    s = re.sub(r"\b(?:lvl|lv|l)\s*([1-9])\b", r"level \1", s, flags=re.I)
    s = re.sub(r"\b([1-9])(?:st|nd|rd|th)[\-\s]+level\b", r"level \1", s, flags=re.I)
    s = re.sub(r"\bm-u\b", "magic-user", s, flags=re.I)
    return s


def parse_character_profile(character_text: str) -> dict[str, Any]:
    """
    Deterministic zero-LLM parser for the 1-page Character Profile slot.
    Extracts class, level, abilities, memorized/spellbook lines, HP/AC, and AD&D 1e max spell level.
    """
    raw = (character_text or "").strip()
    if not raw:
        return {"present": False}

    cls_match = _ALL_CLASSES_RE.search(raw)
    char_class = _CLASS_CANONICAL.get(cls_match.group(1).lower(), "") if cls_match else ""

    # Character level (e.g., "Level 7 Cleric", "Lv 7", "7th level", "Cleric 7")
    char_level: Optional[int] = None
    m_lv = re.search(r"\b(?:level|lvl|lv)\.?\s*(\d{1,2})\b", raw, re.I)
    if not m_lv:
        m_lv = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)[\-\s]+level\b", raw, re.I)
    if not m_lv and cls_match:
        m_lv = re.search(rf"\b{re.escape(cls_match.group(1))}\s+(\d{{1,2}})\b", raw, re.I)
    if m_lv:
        char_level = int(m_lv.group(1))

    # Name heuristic (first token(s) before comma/dash/newline)
    first_line = raw.splitlines()[0].strip()
    name = re.split(r"[,(\-—|:]", first_line)[0].strip()
    if len(name) > 40 or _ALL_CLASSES_RE.search(name):
        name = ""

    # Ability scores (STR/INT/WIS/DEX/CON/CHA)
    abilities: dict[str, int] = {}
    for ab in ("STR", "INT", "WIS", "DEX", "CON", "CHA"):
        m_ab = re.search(rf"\b{ab}\s*[:=]?\s*(\d{{1,2}})\b", raw, re.I)
        if m_ab:
            abilities[ab] = int(m_ab.group(1))

    # HP & AC
    hp_m = re.search(r"\bHP\s*[:=]?\s*(\d+(?:/\d+)?)", raw, re.I)
    ac_m = re.search(r"\bAC\s*[:=]?\s*(-?\d+)", raw, re.I)

    # Extract explicit spellbook / memorized spell mentions
    memorized: list[str] = []
    spellbook: list[str] = []
    for ln in raw.splitlines():
        ll = ln.lower()
        if any(k in ll for k in ("memorized", "prepared")):
            after = ln.split(":", 1)[-1] if ":" in ln else ln
            memorized.extend(x.strip(" .;*") for x in re.split(r"[,;]", after) if len(x.strip(" .;*")) >= 3)
        if any(k in ll for k in ("spellbook", "spell book", "known spells")):
            after = ln.split(":", 1)[-1] if ":" in ln else ln
            spellbook.extend(x.strip(" .;*") for x in re.split(r"[,;]", after) if len(x.strip(" .;*")) >= 3)

    # Compute AD&D 1e max castable spell level
    max_spell_level = 0
    if char_class in _MAX_SPELL_LEVEL_BY_CLASS and char_level:
        for min_clv, slv in _MAX_SPELL_LEVEL_BY_CLASS[char_class]:
            if char_level >= min_clv:
                max_spell_level = slv
        # Cleric Wisdom cap/bonus note: WIS < 17 caps 6th/7th, WIS >= 13 grants bonus spells
        if char_class == "cleric" and "WIS" in abilities:
            wis = abilities["WIS"]
            if wis < 17 and max_spell_level >= 6:
                max_spell_level = 5
            elif wis < 18 and max_spell_level >= 7:
                max_spell_level = 6

    return {
        "present": True,
        "name": name,
        "class_name": char_class,
        "level": char_level,
        "abilities": abilities,
        "hp": hp_m.group(1) if hp_m else None,
        "ac": ac_m.group(1) if ac_m else None,
        "max_spell_level": max_spell_level,
        "memorized_spells": memorized[:24],
        "spellbook_spells": spellbook[:40],
        "is_spellcaster": char_class in _MAX_SPELL_LEVEL_BY_CLASS,
    }


def _extract_compared_entities(raw_q: str) -> list[str]:
    """Deterministically extracts explicit X vs Y items from compare/contrast questions."""
    q = (raw_q or "").strip()
    m = _VS_SPLIT_RE.search(q)
    if not m:
        return []
    a, b = m.group(1).strip(" ?.,"), m.group(2).strip(" ?.,")
    # Strip leading filler phrases ("should I cast X", "the spells X")
    lead_strip = re.compile(
        r"^(?:should\s+i\s+(?:cast|use|pick|memorize|take)\s+|which\s+is\s+better[,:\s]+|between\s+|the\s+spells?\s+)",
        re.I,
    )
    a = lead_strip.sub("", a).strip()
    b = lead_strip.sub("", b).strip()
    # Reject generic non-entity phrases like "compare and contrast"
    bad = {"compare", "contrast", "me", "my", "them", "those", "it", "one", "spell", "spells", "best"}
    out = [x for x in (a, b) if len(x) >= 3 and x.lower() not in bad]
    return out if len(out) == 2 else []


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
    metanyms_cfg: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Deterministic-First 5W+H + Theme/Metanym + Granularity Intent Analyzer.
    Returns a structured dict guiding top-down vs. bottom-up retrieval and synthesis.
    """
    cfg = metanyms_cfg or load_metanyms_config()
    raw_q = (user_query or "").strip()
    norm_q = _normalize_shorthand(raw_q)
    ql = norm_q.lower()
    char_info = parse_character_profile(character_text)

    # Extract explicit spell level & class mentioned in the question
    m_sl = _SPELL_LEVEL_RE.search(raw_q)
    spell_level = int(m_sl.group(1) or m_sl.group(2)) if m_sl else None
    m_cls = _ALL_CLASSES_RE.search(raw_q)
    query_class = _CLASS_CANONICAL.get(m_cls.group(1).lower(), "") if m_cls else ""

    # Extract themes, categories, metanyms deterministically from metanyms.json (0 LLM calls!)
    themes = _classify_themes(norm_q, cfg)
    categories = _classify_categories(norm_q, cfg)
    metanyms = _extract_metanyms(norm_q, cfg)
    compared_entities = _extract_compared_entities(raw_q)

    # Determine canonical granularity mode (Tier 1 deterministic rules)
    is_char_sheet_only = bool(_CHAR_SHEET_ONLY_RE.search(norm_q))
    is_char_avail = bool(_CHAR_AVAILABLE_RE.search(norm_q))
    is_compare = bool(_COMPARE_CONTRAST_RE.search(norm_q)) or bool(compared_entities)
    is_general = bool(_GENERAL_OVERVIEW_RE.search(norm_q))

    # Only inherit the Character Profile's class on personal/available/recommendation/level-list queries —
    # NEVER lock named specific lookups ("tell me about magic missile") to the PC's class!
    refs_pc = bool(re.search(r"\b(my|mine|for\s+me|to\s+me|can\s+i|do\s+i|should\s+i|i\s+have|am\s+i)\b", raw_q, re.I))
    inherit_pc_class = refs_pc or is_char_avail or (is_compare and not compared_entities) or (is_general and spell_level is not None)
    effective_class = query_class or (char_info.get("class_name") or "" if inherit_pc_class else "")

    # Priority resolution:
    # 1. Pure character sheet / spellbook lookup ("show me my spellbook") — unless also asking "best" or "compare"
    # 2. Compare & Contrast / Tactical Best-For-Me ("what is the best l4 spell for me", "compare X vs Y")
    # 3. Character-scoped availability ("show me the spells available to me", "what are my level 4 cleric spells")
    # 4. General Overview / List ("give me a list of l4 spells", "summarize combat")
    # 5. Specific Drill-Down ("tell me about Cure Serious Wounds", "how much does a sage cost")
    if is_char_sheet_only and not is_compare and not is_char_avail:
        mode = "character_sheet_only"
        needs_books = False
        confidence = 0.95
    elif is_compare:
        mode = "compare_contrast"
        needs_books = True
        confidence = 0.92
    elif is_char_avail:
        mode = "character_available"
        needs_books = True
        confidence = 0.93
    elif is_general:
        mode = "general_overview"
        needs_books = True
        confidence = 0.90
    else:
        mode = "specific_drilldown"
        needs_books = True
        confidence = 0.86

    # Determine target spell levels & excluded rival classes for deterministic sifting!
    target_spell_levels: list[int] = []
    if spell_level is not None:
        target_spell_levels = [spell_level]
    elif mode == "character_available" and char_info.get("max_spell_level"):
        target_spell_levels = list(range(1, int(char_info["max_spell_level"]) + 1))

    # Rival classes explicitly NOT requested by the user (prevents Wizard/Druid spells leaking into Cleric queries!)
    mentioned_classes = {
        _CLASS_CANONICAL.get(m.group(1).lower(), "")
        for m in _ALL_CLASSES_RE.finditer(raw_q)
    }
    mentioned_classes.discard("")
    excluded_classes: list[str] = []
    if effective_class in _RIVAL_SPELLCASTER_GROUPS and len(mentioned_classes) <= 1:
        excluded_classes = [
            rc for rc in _RIVAL_SPELLCASTER_GROUPS[effective_class]
            if rc not in mentioned_classes and rc != effective_class
        ]

    # Output format control: concise list vs. full verbatim drill-down!
    wants_details = bool(_DETAIL_EXPLICIT_RE.search(norm_q)) or mode == "specific_drilldown"
    wants_list = (mode in ("general_overview", "character_available")) and not bool(_DETAIL_EXPLICIT_RE.search(norm_q))

    # Build deterministic enriched search query (AD&D 1e ordinals + PC class/level — no duplicate words!)
    search_query = norm_q
    if mode in ("character_available", "compare_contrast", "general_overview") and "spell" in ql:
        add_bits: list[str] = []
        if effective_class and effective_class not in ql:
            add_bits.append(effective_class)
        if spell_level is not None:
            ord_s, word_s = _ORDINAL_FORMS.get(spell_level, (f"{spell_level}th", str(spell_level)))
            if f"level {spell_level}" not in ql:
                add_bits.append(f"level {spell_level}")
            add_bits.append(f"{ord_s} level {word_s} level")
        elif mode == "character_available" and char_info.get("max_spell_level"):
            max_sl = int(char_info["max_spell_level"])
            ord_terms = " ".join(_ORDINAL_FORMS[lv][0] for lv in range(1, min(max_sl, 5) + 1) if lv in _ORDINAL_FORMS)
            add_bits.append(f"level 1 to {max_sl} {ord_terms} usable")
        if "table" not in ql and mode in ("character_available", "general_overview"):
            add_bits.append("table list")
        if add_bits:
            search_query = f"{norm_q} {' '.join(add_bits)}".strip()

    # Check if Tier 2 Micro-LLM follow-up resolution is genuinely required
    parser_tier = "tier1_deterministic"
    has_recent = bool(recent_messages)
    has_pronoun_cue = bool(_FOLLOWUP_PRONOUN_RE.search(raw_q))
    is_very_short_followup = has_recent and len(raw_q.split()) <= 5 and mode == "specific_drilldown"
    needs_tier2 = has_recent and (has_pronoun_cue or is_very_short_followup)

    if needs_tier2 and llm_client is not None and llm_client.is_reachable():
        hist_ctx = "\n".join(
            f"{m.get('role', 'user').upper()}: {(m.get('content') or '')[:280]}"
            for m in (recent_messages or [])[-4:]
        )
        prompt = (
            "You are a fast D&D 1e query intent & reference resolver. Resolve pronouns/references "
            "('it', 'the first one', 'compare those two', 'best for me') using the recent chat and character profile.\n"
            "Return STRICT JSON ONLY:\n"
            "{\n"
            '  "search_query": "standalone rulebook search query",\n'
            '  "mode": "general_overview | specific_drilldown | compare_contrast | character_available | character_sheet_only",\n'
            '  "compared_entities": ["optional exact entity names if comparing 2-4 specific items"],\n'
            '  "needs_books": true\n'
            "}\n\n"
            + (f"CHARACTER PROFILE:\n{character_text[:600]}\n\n" if character_text.strip() else "")
            + (f"SUMMARY:\n{history_summary[:400]}\n\n" if history_summary else "")
            + (f"RECENT CHAT:\n{hist_ctx}\n\n" if hist_ctx else "")
            + f"LATEST USER MESSAGE:\n{raw_q}"
        )
        try:
            raw_out = llm_client.chat(
                model,
                prompt,
                temperature=0.0,
                num_ctx=4096,
                num_predict=180,
                json_mode=True,
                think=False,
            )
            m = re.search(r"\{.*\}", raw_out or "", re.S)
            if m:
                obj = json.loads(m.group(0))
                rq = str(obj.get("search_query") or "").strip()
                rm = str(obj.get("mode") or obj.get("intent") or "").strip()
                if rq and len(rq) >= 3:
                    search_query = _normalize_shorthand(rq)
                valid_modes = {
                    "general_overview",
                    "specific_drilldown",
                    "compare_contrast",
                    "character_available",
                    "character_sheet_only",
                }
                # Support legacy "list_overview" / "detail_lookup" strings from tests/stubs cleanly
                legacy_map = {"list_overview": "general_overview", "detail_lookup": "specific_drilldown"}
                rm = legacy_map.get(rm, rm)
                if rm in valid_modes:
                    mode = rm
                if isinstance(obj.get("compared_entities"), list) and obj["compared_entities"]:
                    compared_entities = [str(x).strip() for x in obj["compared_entities"] if str(x).strip()][:4]
                if isinstance(obj.get("needs_books"), bool):
                    needs_books = obj["needs_books"]
                parser_tier = "tier2_micro_llm"
                # Refresh themes/metanyms on resolved standalone query
                themes = _classify_themes(search_query, cfg) or themes
                categories = _classify_categories(search_query, cfg) or categories
                metanyms = sorted(set(metanyms + _extract_metanyms(search_query, cfg)))
        except Exception:
            pass

    # Assemble 5W+H fingerprint
    who_actor = char_info.get("name") or effective_class or "player"
    five_w_h = {
        "who": {
            "actor": who_actor,
            "class": effective_class or None,
            "level": char_info.get("level"),
            "targets": compared_entities or ([effective_class] if effective_class else []),
        },
        "what": {
            "mode": mode,
            "topic": search_query,
            "spell_level": spell_level,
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
                "character_available": "pyramid_span_plus_character_filter",
                "compare_contrast": "multi_entity_block_drilldown_plus_character",
                "general_overview": "top_down_book_chapter_section_mapreduce",
                "specific_drilldown": "top_down_book_to_block_direct",
            }[mode]
        },
    }

    # Backwards-compatible legacy intent tag
    legacy_intent = "list_overview" if mode in ("general_overview", "character_available") else "detail_lookup"

    return {
        "mode": mode,
        "legacy_intent": legacy_intent,
        "parser_tier": parser_tier,
        "confidence": confidence,
        "needs_books": needs_books,
        "search_query": search_query,
        "normalized_query": norm_q,
        "spell_level": spell_level,
        "target_spell_levels": target_spell_levels,
        "effective_class": effective_class,
        "excluded_classes": excluded_classes,
        "wants_list": wants_list,
        "wants_details": wants_details,
        "compared_entities": compared_entities,
        "themes": themes,
        "categories": categories,
        "metanyms": metanyms,
        "character_parsed": char_info,
        "five_w_h": five_w_h,
    }
