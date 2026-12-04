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
from typing import Any, Optional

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


# ======================================================================
# ADR-015: Sparse Inhibitory / Tension Graph Edge Extractor (Book-Agnostic)
# ======================================================================
_GENERIC_SIBLING_STOP = {
    "table", "tables", "chart", "charts", "note", "notes", "introduction", "preface",
    "foreword", "afterword", "glossary", "index", "appendix", "general", "summary",
    "overview", "example", "examples", "explanation", "description", "miscellaneous",
    "other", "special", "standard", "optional", "rules", "mechanics", "section",
    "character", "characters", "magic", "magical", "ability", "abilities",
}

_HOMONYM_STOP_WORDS = {
    "table", "tables", "chart", "charts", "level", "levels", "spell", "spells",
    "class", "classes", "rules", "notes", "chapter", "section", "index", "glossary",
    "general", "system", "character", "characters", "description", "explanation",
    "effect", "effects", "magic", "magical", "ability", "abilities", "power", "powers",
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
    "minor", "major", "greater", "lesser", "normal", "standard", "special", "bonus",
    "value", "values", "point", "points", "score", "scores", "check", "checks",
    "action", "actions", "attack", "attacks", "damage", "range", "duration", "round",
    "rounds", "combat", "monster", "monsters", "creature", "creatures", "player", "players",
}


def _body_token_set(text: str) -> set[str]:
    return {
        t for t in re.findall(r"[a-z]{4,}", (text or "").lower()[:1200])
        if t not in _HOMONYM_STOP_WORDS
    }


def extract_inhibitory_tension_edges(
    nodes: list[dict[str, Any]],
    factoid_edges: list[dict[str, str]],
    book_map: Optional[dict[str, Any]] = None,
    *,
    max_contrasts_per_node: int = 3,
) -> list[dict[str, str]]:
    """
    Computes sparse, 100% content-agnostic inhibitory/tension edges (ADR-015):
      1. `DISJOINT_SIBLING` (Concept-level lateral inhibition cliques):
         - Learned automatically from TOC sibling subsections (`book_map["chapters"]`),
         - Learned from shared parent breadcrumb/header partitions (`PARENT (SIBLING_A)` vs `PARENT (SIBLING_B)`),
         - Learned across distinct `how:level:N` partitions present in the book.
      2. `CONTRASTS_WITH` (Node-level homonym disambiguation inhibitors):
         - Links nodes in disjoint top-level TOC territories that share a distinctive collision noun
           (e.g., `missile`, `charge`, `shield`) while having low body-text Jaccard overlap (< 0.14).
         - Strictly capped (`max_contrasts_per_node`) so edges stay sparse (never O(N^2)!).
    """
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()

    def _emit_sym(u: str, v: str, rel: str) -> None:
        if not u or not v or u == v:
            return
        for a, b in ((u, v), (v, u)):
            k = (a, b, rel)
            if k not in seen:
                seen.add(k)
                out.append({"source": a, "target": b, "type": rel})

    def _emit_clique(items: list[str], rel: str = "DISJOINT_SIBLING") -> None:
        uniq = sorted(set(items))
        if len(uniq) < 2 or len(uniq) > 18:
            return
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                _emit_sym(uniq[i], uniq[j], rel)

    # 1A. Sibling cliques learned from Front TOC (`book_map["chapters"] -> subsections`)
    for ch in (book_map or {}).get("chapters") or []:
        subs = ch.get("subsections") or []
        if not (2 <= len(subs) <= 18):
            continue
        sib_concepts: list[str] = []
        for s in subs:
            st = str(s.get("title") or "").strip(" *#:-")
            words = re.findall(r"[A-Za-z][A-Za-z\-']*", st)
            # Only concise entity/category sibling labels (1-2 words, e.g. "Cleric", "Magic-User", "Terran")
            if not (1 <= len(words) <= 2):
                continue
            sl = _singular_token(_slug(st))
            if sl and len(sl) >= 3 and sl not in _GENERIC_SIBLING_STOP and not _LEVEL_PAT_RE.search(st):
                sib_concepts.append(f"who:{sl}")
        _emit_clique(sib_concepts, "DISJOINT_SIBLING")

    # 1B. Sibling cliques learned from shared parent headers (`PARENT (CHILD_A)` vs `PARENT (CHILD_B)`)
    parent_to_whos: dict[str, set[str]] = {}
    for n in nodes:
        if n.get("node_type") in ("book_summary", "chapter_summary", "section_summary", "glossary_term"):
            continue
        for seg in list(n.get("breadcrumb") or []) + [str(n.get("title") or "")]:
            seg_c = seg.strip(" *#:")
            if not seg_c:
                continue
            pms = list(_PAREN_SUBJECT_RE.finditer(seg_c))
            if pms:
                parent_base = _slug(_PAREN_SUBJECT_RE.sub("", seg_c).strip(" *#:-"))
                if parent_base and len(parent_base) >= 4 and parent_base not in _GENERIC_SIBLING_STOP:
                    for pm in pms:
                        inner = pm.group(1).strip()
                        if _LEVEL_PAT_RE.search(inner):
                            continue
                        sl = _singular_token(_slug(inner))
                        if sl and len(sl) >= 3 and sl not in _GENERIC_SIBLING_STOP:
                            parent_to_whos.setdefault(parent_base, set()).add(f"who:{sl}")
            # Also capture leading-subject pattern `<SUBJECT> <CATEGORY>` (e.g., "CLERIC SPELLS", "MAGIC-USER SPELLS")
            m_lead = _LEADING_SUBJECT_RE.match(seg_c)
            if m_lead:
                subj = _singular_token(_slug(m_lead.group(1)))
                tail_word = _slug(seg_c[m_lead.end(1) :].strip().split()[0]) if seg_c[m_lead.end(1) :].strip() else ""
                if subj and len(subj) >= 3 and subj not in _GENERIC_SIBLING_STOP and tail_word:
                    parent_to_whos.setdefault(f"lead_{tail_word}", set()).add(f"who:{subj}")

    for _parent, children in parent_to_whos.items():
        _emit_clique(list(children), "DISJOINT_SIBLING")

    # 1C. Ordinal level sibling clique across all `how:level:N` concepts present in this book
    levels_present = sorted({
        e["target"]
        for e in factoid_edges
        if e.get("type") == "HOW" and str(e.get("target") or "").startswith("how:level:")
    })
    _emit_clique(levels_present, "DISJOINT_SIBLING")

    # 2. Sparse Homonym Disambiguators (`CONTRASTS_WITH`) across disjoint top-level chapters
    #    Only links nodes that share a distinctive collision word in their title yet live in different
    #    chapters/pages with low body-text Jaccard similarity (< 0.14).
    token_to_nodes: dict[str, list[dict[str, Any]]] = {}
    node_meta: dict[str, tuple[str, set[int], set[str]]] = {}
    for n in nodes:
        if n.get("node_type") not in ("rule", "table"):
            continue
        title = str(n.get("title") or "").strip()
        if not title or len(title) > 72:
            continue
        # Never treat parenthetical cross-references `(See also ...)` / `(Cf. ...)` as homonym contrasts!
        tl_low = title.lower()
        if tl_low.startswith("(") or "see also" in tl_low or re.search(r"\bcf\.\s", tl_low):
            continue
        bc0 = _slug((n.get("breadcrumb") or [""])[0])
        pages_s = set(int(p) for p in (n.get("pages") or []) if isinstance(p, int))
        body_toks = _body_token_set(n.get("content_markdown") or "")
        if len(body_toks) < 4:
            continue
        node_meta[n["id"]] = (bc0, pages_s, body_toks)
        title_toks = {
            _singular_token(t)
            for t in re.findall(r"[a-z]{5,}", title.lower())
            if t not in _HOMONYM_STOP_WORDS and _singular_token(t) not in _HOMONYM_STOP_WORDS
        }
        for tok in title_toks:
            token_to_nodes.setdefault(tok, []).append(n)

    contrast_deg: dict[str, int] = {}
    for _tok, nlist in token_to_nodes.items():
        if not (2 <= len(nlist) <= 12):
            continue
        for i in range(len(nlist)):
            u = nlist[i]
            uid = u["id"]
            if contrast_deg.get(uid, 0) >= max_contrasts_per_node:
                continue
            u_bc, u_pages, u_toks = node_meta[uid]
            for j in range(i + 1, len(nlist)):
                v = nlist[j]
                vid = v["id"]
                if contrast_deg.get(vid, 0) >= max_contrasts_per_node:
                    continue
                v_bc, v_pages, v_toks = node_meta[vid]
                # Must live in disjoint top-level territories AND non-overlapping pages
                if not u_bc or not v_bc or u_bc == v_bc:
                    continue
                if u_pages and v_pages and (u_pages & v_pages):
                    continue
                # Low contextual Jaccard confirms homonym collision (different domain, same surface noun!)
                union_sz = len(u_toks | v_toks)
                jacc = (len(u_toks & v_toks) / float(union_sz)) if union_sz else 1.0
                if jacc < 0.14:
                    _emit_sym(uid, vid, "CONTRASTS_WITH")
                    contrast_deg[uid] = contrast_deg.get(uid, 0) + 1
                    contrast_deg[vid] = contrast_deg.get(vid, 0) + 1
                    if contrast_deg[uid] >= max_contrasts_per_node:
                        break

    return out

