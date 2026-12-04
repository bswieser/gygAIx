"""
Content-Agnostic Factoid Cluster & Typed 5W+1H Edge Extractor (`src/factoid_graph.py`).

Implements ADR-012: Instead of adding more coarse, high-degree category/theme super-hubs,
extracts low-degree, book-agnostic `5W+1H` edges (`WHO`, `WHAT`, `WHERE`, `WHEN`, `WHY`, `HOW`)
from ANY manual's structural metadata:
  - `structured_data["properties"]` (from `property_list` generic `Key: Value` pairs)
  - `structured_data["table_intent"]` (`table_kind`, `roll_spec`, `inputs`, `outputs`)
  - `breadcrumb` & `title` parenthetical subjects & universal numeric/ordinal levels
Works identically on RPG manuals, bestiaries, adventure modules, board games, and technical guides
with ZERO hardcoded book titles, spell names, or domain-specific regexes.
"""

from __future__ import annotations

import re
from typing import Any

# Generic English ordinal/level patterns (book-agnostic: works for levels, tiers, chapters, stages, ranks)
_WORD_TO_NUM = {
    "first": 1, "1st": 1,
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5,
    "sixth": 6, "6th": 6,
    "seventh": 7, "7th": 7,
    "eighth": 8, "8th": 8,
    "ninth": 9, "9th": 9,
}

_LEVEL_PAT_RE = re.compile(
    r"\b(?:(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|1st|2nd|3rd|4th|5th|6th|7th|8th|9th)\s+level"
    r"|level\s+([1-9])\b)",
    re.I,
)

# Universal property-key -> 5W+1H dimension mapping (generic English metadata keys, NOT game-specific!)
_PROP_DIM_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("WHO", ("class", "race", "type", "owner", "faction", "alignment", "target", "actor", "creature", "role", "audience", "user", "character", "caster")),
    ("WHEN", ("time", "duration", "frequency", "phase", "round", "turn", "segment", "age", "schedule", "timing", "trigger", "cooldown")),
    ("WHERE", ("range", "area", "location", "habitat", "terrain", "zone", "distance", "region", "room", "environment", "climate")),
    ("HOW", ("level", "tier", "rank", "cost", "price", "roll", "dice", "component", "weight", "speed", "rate", "chance", "bonus", "penalty", "modifier", "armor", "hit", "movement", "size")),
    ("WHY", ("save", "saving", "counter", "purpose", "goal", "requirement", "prerequisite", "morale", "loyalty", "motivation")),
    ("WHAT", ("effect", "damage", "attack", "defense", "output", "treasure", "ability", "power", "action", "result")),
]

_PAREN_SUBJECT_RE = re.compile(r"\(([A-Za-z][A-Za-z0-9 \-']{2,28})\)")
_LEADING_SUBJECT_RE = re.compile(
    r"^\s*([A-Za-z][A-Za-z\-]{2,20})\s+(?:spells?|abilities|skills?|classes?|powers?|tables?|charts?|actions?)\b",
    re.I,
)


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return s[:40]


def _singular_token(slug_s: str) -> str:
    if len(slug_s) >= 5 and slug_s.endswith("s") and not slug_s.endswith(("ss", "us", "is")):
        return slug_s[:-1]
    return slug_s


def classify_property_key_5w1h(key: str) -> str:
    """Maps any generic metadata property key (`Range`, `Duration`, `Level`, `Cost`, etc.) to a 5W+1H edge type."""
    kl = (key or "").lower()
    for dim, kws in _PROP_DIM_KEYWORDS:
        if any(kw in kl for kw in kws):
            return dim
    return "WHAT"


def extract_levels_generic(text: str) -> list[int]:
    """Extracts generic numeric levels (`1st level`, `First Level`, `Level 4`) from any text."""
    found: set[int] = set()
    for m in _LEVEL_PAT_RE.finditer(text or ""):
        if m.group(1):
            n = _WORD_TO_NUM.get(m.group(1).lower())
            if n:
                found.add(n)
        elif m.group(2):
            found.add(int(m.group(2)))
    return sorted(found)


def extract_factoid_5w1h_edges(node: dict[str, Any]) -> list[dict[str, str]]:
    """
    Extracts typed `5W+1H` edges (`WHO`, `WHAT`, `WHERE`, `WHEN`, `WHY`, `HOW`) for a single
    indexed node purely from its structure (`properties`, `table_intent`, `breadcrumb`, `title`,
    table headers). Zero hardcoded book/entity vocabularies!
    """
    nid = node.get("id") or ""
    if not nid or node.get("node_type") in ("book_summary", "chapter_summary", "section_summary"):
        return []

    edges: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _emit(rel: str, target: str) -> None:
        t = target.strip()
        if not t or len(t) < 3:
            return
        k = (rel, t)
        if k not in seen:
            seen.add(k)
            edges.append({"source": nid, "target": t, "type": rel})

    title = str(node.get("title") or "")
    breadcrumb = [str(b) for b in (node.get("breadcrumb") or []) if b]
    md = str(node.get("content_markdown") or "")
    sd = node.get("structured_data") if isinstance(node.get("structured_data"), dict) else {}

    # 1. Parenthetical subjects in running headers / breadcrumbs / titles
    #    e.g., "SPELL TABLES (CLERIC)" -> WHO:cleric, WHAT:spell_tables
    #    e.g., "CHARACTER CLASSES (DRUID)" -> WHO:druid, WHAT:character_classes
    #    e.g., "HIRELINGS (EXPERT HIRELINGS)" -> WHAT:hirelings
    for seg in breadcrumb + [title]:
        seg_clean = seg.strip("*# :")
        if not seg_clean:
            continue
        for pm in _PAREN_SUBJECT_RE.finditer(seg_clean):
            inner = pm.group(1).strip()
            # Skip pure level parentheticals like "(7TH LEVEL)" — handled by level extractor below!
            if _LEVEL_PAT_RE.search(inner):
                continue
            sl = _singular_token(_slug(inner))
            if sl and len(sl) >= 3:
                _emit("WHO", f"who:{sl}")
        # Main subject before parentheses (also captures "<SUBJECT> SPELLS/ABILITIES/CLASSES" headers generically!)
        base = _PAREN_SUBJECT_RE.sub("", seg_clean).strip(" *#:-")
        m_lead = _LEADING_SUBJECT_RE.match(base)
        if m_lead:
            lsl = _singular_token(_slug(m_lead.group(1)))
            if lsl and len(lsl) >= 3:
                _emit("WHO", f"who:{lsl}")
        bsl = _slug(base)
        if bsl and len(bsl) >= 3 and len(bsl.split("_")) <= 4:
            _emit("WHAT", f"what:{bsl}")
            # If a single-word title/header is a clean entity/class/group name (e.g. "Clerics", "Sages", "Weapons"), also link singular WHO/WHAT
            bsing = _singular_token(bsl)
            if "_" not in bsing and len(bsing) >= 4:
                _emit("WHO", f"who:{bsing}")

    # 2. Universal numeric/ordinal levels in title, breadcrumb, or table header row!
    first_lines = "\n".join(md.splitlines()[:4])
    for lv in extract_levels_generic(f"{title} {' '.join(breadcrumb)} {first_lines}"):
        _emit("HOW", f"how:level:{lv}")

    # 3. Generic `property_list` structured Key: Value pairs -> typed 5W+1H edges!
    props = sd.get("properties") if isinstance(sd.get("properties"), dict) else {}
    for k, v in list(props.items())[:16]:
        dim = classify_property_key_5w1h(str(k))
        k_sl = _slug(str(k))
        v_str = str(v or "").strip()
        v_sl = _slug(v_str)[:28]
        if k_sl == "level" and re.fullmatch(r"[1-9]", v_str):
            _emit("HOW", f"how:level:{v_str}")
        elif k_sl and v_sl:
            _emit(dim, f"{dim.lower()}:{k_sl}:{v_sl}")

    # 4. Generic `table_intent` metadata -> HOW (roll_spec) & WHAT (table_kind / outputs)
    ti = sd.get("table_intent") if isinstance(sd.get("table_intent"), dict) else {}
    if ti:
        tk = _slug(str(ti.get("table_kind") or ""))
        if tk:
            _emit("HOW", f"how:table_kind:{tk}")
        rs = _slug(str(ti.get("roll_spec") or ""))
        if rs:
            _emit("HOW", f"how:roll:{rs}")
        for out_col in (ti.get("outputs") or [])[:4]:
            osl = _slug(str(out_col))
            if osl and len(osl) >= 3:
                _emit("WHAT", f"what:{osl}")

    return edges
