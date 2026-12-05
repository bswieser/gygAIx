"""
Stage 2: Semantic Chunks (Intent), 768-d Vector Index, Categories, Metanyms, & Rules Graph.

Takes `book.json` + `glossary.json` from Stage 1 and builds a fast, zero-server
SQLite + FTS5 + 768-d float32 NumPy + NetworkX Knowledge Base (`knowledge/dnd_rules.db`)
that an AI Dungeon Master or Player agent can query to learn and adjudicate D&D rules.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional

import networkx as nx
import numpy as np

from src.book_cursor import OllamaClient, extract_inline_subtopic, get_effective_page_blocks
from src.factoid_graph import extract_factoid_5w1h_edges, extract_inhibitory_tension_edges
from src.table_intent import classify_table_intent

METANYMS_PATH = Path(__file__).parent / "metanyms.json"
EMBED_DIM = 768
DEFAULT_EMBED_URL = "http://127.0.0.1:11434"


def load_metanyms_config() -> dict[str, Any]:
    return json.loads(METANYMS_PATH.read_text(encoding="utf-8"))


def merge_book_map_metanyms(base_cfg: dict[str, Any], book_map: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Merges Pre-Reader Index `see` aliases & Glossary aliases into runtime metanym expansion."""
    cfg = {
        "categories": list(base_cfg.get("categories", [])),
        "category_keywords": dict(base_cfg.get("category_keywords", {})),
        "theme_keywords": dict(base_cfg.get("theme_keywords", {})),
        "metanyms": {k: list(v) for k, v in base_cfg.get("metanyms", {}).items()},
    }
    if not book_map:
        return cfg

    # Index `Term see Canonical` -> canonical: [aliases...]
    for src_dict in (book_map.get("index_metanyms") or {}, book_map.get("seed_metanyms") or {}):
        for canonical, aliases in src_dict.items():
            key = _slugify(canonical)
            existing = cfg["metanyms"].setdefault(key, [])
            for term in [canonical, *(aliases if isinstance(aliases, list) else [aliases])]:
                t = str(term).strip()
                if t and t.lower() not in {x.lower() for x in existing}:
                    existing.append(t)
    return cfg


# ======================================================================
# 768-d Embedding Engine (Strictly Localhost Ollama `nomic-embed-text`)
# ======================================================================
class Embedder768:
    """
    Produces normalized 768-dimensional float32 vectors via Ollama `nomic-embed-text`.
    Defaults strictly to `http://localhost:11434` so lightweight 260 MB embeddings never
    compete with 7B-8B VLMs on the LAN GPU server.
    """

    def __init__(
        self,
        embed_url: str = DEFAULT_EMBED_URL,
        model: str = "nomic-embed-text:latest",
        dry_run: bool = False,
        ollama_url: Optional[str] = None,
    ):
        # Note: explicit `embed_url` always wins; ignore legacy LAN `ollama_url` unless caller overrides `embed_url`
        target_url = embed_url or DEFAULT_EMBED_URL
        self.embed_url = target_url.rstrip("/")
        self.model = model
        self.dry_run = dry_run
        self.client = OllamaClient(self.embed_url, timeout_s=30)
        self.online = False
        if not dry_run:
            if self.client.is_reachable() and self.client._available_models and any(
                m.startswith(self.model.split(":")[0]) for m in self.client._available_models
            ):
                self.online = True

    def embed_document(self, text: str) -> tuple[np.ndarray, str]:
        return self._embed(f"search_document: {text}")

    def embed_documents_batch(self, texts: list[str], batch_size: int = 32) -> tuple[list[np.ndarray], str]:
        """Batched 768-d document embeddings via Ollama `/api/embed` (8-12x faster than single calls)."""
        if not texts:
            return [], self.model if self.online else "offline_hash_768_fallback"
        prefixed = [f"search_document: {t}" for t in texts]
        if self.online:
            try:
                from src.llm_pool import get_global_llm_pool
                pool_ctx = get_global_llm_pool().reserve_embed_slot()
            except Exception:
                import contextlib
                pool_ctx = contextlib.nullcontext()
            with pool_ctx:
                raw_vecs = self.client.embed_batch(prefixed, model=self.model, batch_size=batch_size)
            out: list[np.ndarray] = []
            for v in raw_vecs:
                vec = np.asarray(v, dtype=np.float32)
                if vec.shape[0] != EMBED_DIM:
                    raise RuntimeError(f"Expected {EMBED_DIM}-d vector from {self.model}, got {vec.shape[0]}")
                norm = float(np.linalg.norm(vec))
                out.append(vec / norm if norm > 0 else vec)
            return out, self.model
        if not self.dry_run:
            raise RuntimeError(
                f"768-d embedder ({self.model}) is unreachable at {self.embed_url}. "
                "Start localhost Ollama so real nomic-embed-text vectors are never mixed with offline hash vectors "
                "(or pass --dry-run explicitly for offline testing)."
            )
        out = []
        for pt in prefixed:
            v, _ = self._embed(pt)
            out.append(v)
        return out, "offline_hash_768_fallback"

    def embed_query(self, text: str) -> tuple[np.ndarray, str]:
        return self._embed(f"search_query: {text}")

    def _embed(self, prefixed_text: str) -> tuple[np.ndarray, str]:
        if self.online:
            vec_list = self.client.embed(prefixed_text, model=self.model)
            if len(vec_list) == EMBED_DIM:
                vec = np.asarray(vec_list, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                return (vec / norm if norm > 0 else vec), self.model

        if not self.dry_run:
            raise RuntimeError(
                f"768-d embedder ({self.model}) is unreachable at {self.embed_url}. "
                "Start localhost Ollama so real nomic-embed-text vectors are never mixed with offline hash vectors "
                "(or pass --dry-run explicitly for offline testing)."
            )

        # Deterministic 768-d feature-hashing fallback ONLY in explicit --dry-run mode
        vec = np.zeros(EMBED_DIM, dtype=np.float32)
        tokens = re.findall(r"[a-z0-9_]+", prefixed_text.lower())
        for tok in tokens:
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % EMBED_DIM
            sign = 1.0 if (h[4] & 1) else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        return (vec / norm if norm > 0 else vec), "offline_hash_768_fallback"


# ======================================================================
# Semantic Chunker (Intent-Based Rule / Table / Illustration Grouping)
# ======================================================================
_CROSS_BOOK_PATTERNS = [
    (re.compile(r"\b(?:PHB|PH|Players?\s+Handbook)\s*,?\s*(?:pp?\.\s*(\d+))?", re.I), "ph"),
    (re.compile(r"\b(?:MM|Monster\s+Manual)\s*,?\s*(?:pp?\.\s*(\d+))?", re.I), "mm"),
    (re.compile(r"\b(?:DMG|Dungeon\s+Masters?\s+Guide)\s*,?\s*(?:pp?\.\s*(\d+))?", re.I), "dmg"),
    (re.compile(r"\b(?:DDG|Deities\s*(?:&|and)\s*Demigods)\s*,?\s*(?:pp?\.\s*(\d+))?", re.I), "dd"),
]


def _extract_cross_book_refs(text: str, current_book_id: str) -> list[str]:
    targets: set[str] = set()
    for pat, tgt_book in _CROSS_BOOK_PATTERNS:
        if tgt_book == current_book_id.lower():
            continue
        for m in pat.finditer(text):
            pnum = m.group(1)
            targets.add(f"{tgt_book}:page:{pnum}" if pnum else f"{tgt_book}:book")
    return sorted(targets)


def build_semantic_chunks(
    book_json: dict[str, Any],
    glossary: dict[str, str],
    metanyms_cfg: Optional[dict[str, Any]] = None,
    book_map: Optional[dict[str, Any]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Converts raw decoded pages (`book.json`) into intent-level semantic chunks (`nodes`)
    and typed semantic graph edges (`edges`).
    """
    cfg = merge_book_map_metanyms(metanyms_cfg or load_metanyms_config(), book_map)
    book_id = book_json["book_id"]

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    block_to_node: dict[str, str] = {}

    # 1. Create Glossary nodes first so rule chunks can link to definitions
    glossary_node_ids: dict[str, str] = {}
    for term, definition in glossary.items():
        slug = _slugify(term)
        nid = f"{book_id}:glossary:{slug}"
        glossary_node_ids[term.lower()] = nid
        cats = ["glossary"] + _classify_categories(f"{term} {definition}", cfg)
        themes = _classify_themes(f"{term} {definition}", cfg)
        mets = _extract_metanyms(f"{term} {definition}", cfg)
        nodes.append(
            {
                "id": nid,
                "book_id": book_id,
                "node_type": "glossary_term",
                "title": term,
                "breadcrumb": ["GLOSSARY", term],
                "pages": [],
                "pdf_pages": [],
                "categories": sorted(set(cats))[:3],
                "themes": themes,
                "metanyms": mets,
                "intent": f"Define the AD&D term or abbreviation '{term}'.",
                "content_markdown": f"**{term}:** {definition}",
                "structured_data": None,
                "citation": {"book_id": book_id, "section": "GLOSSARY"},
                "source_blocks": [],
            }
        )

    # 2. Group page blocks into coherent Rule / Table / Illustration chunks
    current_rule: Optional[dict[str, Any]] = None
    chunk_seq = 0

    def flush_rule():
        nonlocal current_rule, chunk_seq
        if current_rule and current_rule["parts"]:
            chunk_seq += 1
            text = "\n\n".join(current_rule["parts"]).strip()
            title = current_rule["title"] or (current_rule["breadcrumb"][-1] if current_rule["breadcrumb"] else f"Rule {chunk_seq}")
            nid = f"{book_id}:rule:{chunk_seq:04d}:{_slugify(title)[:32]}"
            cats = _classify_categories(f"{title} {' '.join(current_rule['breadcrumb'])} {text}", cfg)
            themes = _classify_themes(f"{title} {' '.join(current_rule['breadcrumb'])} {text}", cfg)
            mets = _extract_metanyms(f"{title} {text}", cfg)
            sdata_rule = {"properties": dict(current_rule["properties"])} if current_rule.get("properties") else None
            node = {
                "id": nid,
                "book_id": book_id,
                "node_type": "rule",
                "title": title,
                "breadcrumb": list(current_rule["breadcrumb"]),
                "pages": sorted(set(current_rule["printed_pages"])),
                "pdf_pages": sorted(set(current_rule["pdf_pages"])),
                "categories": cats,
                "themes": themes,
                "metanyms": mets,
                "intent": _infer_intent("rule", title, current_rule["breadcrumb"], text),
                "content_markdown": text,
                "structured_data": sdata_rule,
                "citation": {
                    "book_id": book_id,
                    "printed_pages": sorted(set(current_rule["printed_pages"])),
                    "pdf_pages": sorted(set(current_rule["pdf_pages"])),
                },
                "source_blocks": list(current_rule["source_blocks"]),
            }
            nodes.append(node)
            for bid in current_rule["source_blocks"]:
                block_to_node[bid] = nid
        current_rule = None

    for pdoc in book_json.get("pages", []):
        pdf_p = pdoc["pdf_page"]
        printed_p = pdoc.get("printed_page") or pdf_p

        for blk in get_effective_page_blocks(pdoc):
            role = blk["role"]
            content = blk.get("content", "").strip()
            if not content:
                continue

            # Tables, Illustrations, Diagrams (DOT), & Maps (FSM / Cell-Grid) become standalone Semantic Nodes
            if role in ("table", "illustration", "diagram", "map"):
                flush_rule()
                chunk_seq += 1
                title = (
                    (blk.get("structured_visual") or {}).get("title")
                    or (blk["breadcrumb"][-1] if blk.get("breadcrumb") else f"{role.title()} (p. {printed_p})")
                )
                nid = f"{book_id}:{role}:{chunk_seq:04d}:p{printed_p}"
                base_cat = {
                    "table": ["tables_charts"],
                    "diagram": ["tables_charts", "illustrations"],
                    "map": ["dungeon_adventure", "illustrations"],
                    "illustration": ["illustrations"],
                }[role]
                cats = list(
                    set(
                        base_cat
                        + _classify_categories(f"{title} {content} {blk.get('description', '')}", cfg)
                    )
                )[:4]
                themes = _classify_themes(f"{role} {title} {content} {blk.get('description', '')}", cfg)
                if role in ("diagram", "map") and "visual_spatial" not in themes:
                    themes = ["visual_spatial", *themes][:3]
                mets = _extract_metanyms(f"{title} {content} {blk.get('description', '')}", cfg)
                md = content
                desc = (blk.get("description") or "").strip()
                if role == "illustration" and desc and "\n\n" not in content and desc[:60] not in content:
                    md = f"{content}\n\n{desc}"

                sdata = (
                    dict(blk.get("structured_table") or {})
                    if role == "table"
                    else (blk.get("structured_visual") or {"asset_path": blk.get("asset_path"), "visual_type": role})
                )
                if role == "table":
                    t_intent = classify_table_intent(
                        title,
                        md,
                        breadcrumb=list(blk.get("breadcrumb", [])),
                        structured_table=sdata if isinstance(sdata, dict) else None,
                    )
                    sdata["table_intent"] = t_intent
                    intent_str = t_intent["when_to_use"]
                    if t_intent.get("roll_spec") and t_intent["roll_spec"] not in mets:
                        mets = list(mets) + [t_intent["roll_spec"], t_intent["table_kind"]]
                else:
                    intent_str = _infer_intent(role, title, blk.get("breadcrumb", []), md)
                nodes.append(
                    {
                        "id": nid,
                        "book_id": book_id,
                        "node_type": role,
                        "title": title,
                        "breadcrumb": list(blk.get("breadcrumb", [])),
                        "pages": [printed_p],
                        "pdf_pages": [pdf_p],
                        "categories": cats,
                        "themes": themes,
                        "metanyms": mets,
                        "intent": intent_str,
                        "content_markdown": md,
                        "structured_data": sdata,
                        "citation": blk.get("citation", {"book_id": book_id, "printed_page": printed_p, "pdf_page": pdf_p}),
                        "source_blocks": [blk["id"]],
                    }
                )
                block_to_node[blk["id"]] = nid
                if blk.get("relates_to") and blk["relates_to"] in block_to_node:
                    edges.append({"source": nid, "target": block_to_node[blk["relates_to"]], "type": "RELATES_TO"})
                continue

            # Header starts a fresh Rule Chunk
            if role == "header":
                flush_rule()
                current_rule = {
                    "title": content.lstrip("#").strip(),
                    "subtopic": None,
                    "breadcrumb": list(blk.get("breadcrumb", [])),
                    "printed_pages": [printed_p],
                    "pdf_pages": [pdf_p],
                    "parts": [f"### {content.lstrip('#').strip()}"],
                    "source_blocks": [blk["id"]],
                }
                continue

            # Caption / Footnote / Table Note / Table Footnote List attaches to its parent table/illustration node!
            if role in ("caption", "footnote", "note_or_legend", "list") and blk.get("relates_to") in block_to_node:
                parent_nid = block_to_node[blk["relates_to"]]
                lbl = "Table Notes" if role in ("note_or_legend", "list") else role.title()
                for n in reversed(nodes):
                    if n["id"] == parent_nid:
                        if role == "list":
                            n["content_markdown"] += f"\n\n**{lbl}:**\n{content}"
                        else:
                            n["content_markdown"] += f"\n\n> **{lbl}:** {content}"
                        n["source_blocks"].append(blk["id"])
                        sd = dict(n.get("structured_data") or {})
                        sd.setdefault("linked_notes", []).append({"block_id": blk["id"], "role": role, "text": content})
                        n["structured_data"] = sd
                        break
                block_to_node[blk["id"]] = parent_nid
                continue

            # Inline sub-topic boundary (e.g., "Scribe:", "Ship Crew:", "Spy:", "Weapon Maker:")
            # NEVER split on `property_list` blocks (e.g., "**Level:** 1") or generic continuation labels
            # like "Explanation/Description:" — those belong inside the current entity/rule chunk!
            _CONTINUATION_LABELS = {
                "explanation/description", "explanation", "description", "note", "notes",
                "effect", "effects", "example", "examples", "summary", "details",
                "usage", "remarks", "special", "level", "range", "duration",
                "area of effect", "components", "casting time", "saving throw",
            }
            blk_subtopic = None
            if role != "property_list":
                blk_subtopic = blk.get("subtopic")
                if not blk_subtopic and not blk.get("stitched_from"):
                    blk_subtopic = extract_inline_subtopic(content)
                if blk_subtopic and blk_subtopic.strip(" *:").lower() in _CONTINUATION_LABELS:
                    blk_subtopic = None

            if (
                blk_subtopic
                and not blk.get("stitched_from")
                and (current_rule is None or current_rule.get("subtopic") != blk_subtopic)
            ):
                flush_rule()
                bc = list(blk.get("breadcrumb", []))
                top_bc = bc[0] if bc else book_id.upper()
                current_rule = {
                    "title": blk_subtopic,
                    "subtopic": blk_subtopic,
                    "breadcrumb": [top_bc, blk_subtopic],
                    "printed_pages": [printed_p],
                    "pdf_pages": [pdf_p],
                    "parts": [],
                    "source_blocks": [],
                }

            # Paragraph appends into current Rule Chunk (splitting if chunk grows > ~2200 chars)
            if current_rule is None:
                current_rule = {
                    "title": blk["breadcrumb"][-1] if blk.get("breadcrumb") else f"Page {printed_p} Rules",
                    "subtopic": blk_subtopic,
                    "breadcrumb": list(blk.get("breadcrumb", [])),
                    "printed_pages": [printed_p],
                    "pdf_pages": [pdf_p],
                    "parts": [],
                    "source_blocks": [],
                }
            elif sum(len(p) for p in current_rule["parts"]) > 2200 and not blk.get("stitched_from"):
                prev_bc = list(current_rule["breadcrumb"])
                prev_title = current_rule["title"]
                prev_sub = current_rule.get("subtopic")
                flush_rule()
                current_rule = {
                    "title": prev_title,
                    "subtopic": prev_sub,
                    "breadcrumb": prev_bc,
                    "printed_pages": [printed_p],
                    "pdf_pages": [pdf_p],
                    "parts": [],
                    "source_blocks": [],
                }

            if blk.get("stitched_from") and current_rule["parts"]:
                prev = current_rule["parts"].pop().rstrip()
                joined = f"{prev[:-1]}{content}" if prev.endswith("-") else f"{prev} {content}"
                current_rule["parts"].append(joined)
            else:
                current_rule["parts"].append(content)
            if role == "property_list" and isinstance(blk.get("structured_kv"), dict):
                current_rule.setdefault("properties", {}).update(blk["structured_kv"])
            current_rule["printed_pages"].append(printed_p)
            current_rule["pdf_pages"].append(pdf_p)
            current_rule["source_blocks"].append(blk["id"])

    flush_rule()

    # 3. Build Sequential, Same-Page Adjacency (`NEXT_ON_PAGE`), & Cross-Reference Semantic Graph Edges
    content_nodes = [n for n in nodes if n["node_type"] != "glossary_term"]
    for i in range(len(content_nodes) - 1):
        u, v = content_nodes[i], content_nodes[i + 1]
        edges.append(
            {
                "source": u["id"],
                "target": v["id"],
                "type": "NEXT_IN_BOOK",
            }
        )
        # Same-page & same-section structural adjacency enables 1-hop heat diffusion
        # (headers/footnotes/tables in the same section travel together, NEVER bleeding into unrelated columns!)
        u_pdfs = set(u.get("pdf_pages") or [])
        v_pdfs = set(v.get("pdf_pages") or [])
        u_bc = (u.get("breadcrumb") or [""])[0].strip().lower()
        v_bc = (v.get("breadcrumb") or [""])[0].strip().lower()
        if u_pdfs and (u_pdfs & v_pdfs) and (u_bc == v_bc or not u_bc or not v_bc):
            edges.append(
                {
                    "source": u["id"],
                    "target": v["id"],
                    "type": "NEXT_ON_PAGE",
                }
            )

    # Link explicit cross-references harvested by BookCursor
    title_lookup = {n["title"].lower(): n["id"] for n in nodes}
    for xref in book_json.get("cross_references", []):
        src_nid = block_to_node.get(xref["source_block"])
        if not src_nid:
            continue
        tgt_label = xref["target_label"].lower()
        tgt_nid = glossary_node_ids.get(tgt_label) or title_lookup.get(tgt_label)
        if not tgt_nid:
            # Substring match against tables/rules
            for k, v in title_lookup.items():
                if tgt_label in k or k in tgt_label:
                    tgt_nid = v
                    break
        if tgt_nid and tgt_nid != src_nid:
            edges.append(
                {
                    "source": src_nid,
                    "target": tgt_nid,
                    "type": "DEFINED_IN_GLOSSARY" if xref["ref_type"] == "q_v" else "REFERENCES",
                }
            )

    # Emit CROSS_BOOK_REF, Index Topics, and Content-Agnostic Typed 5W+1H Factoid Edges (ADR-012)
    page_topics_map = (book_map or {}).get("page_topics") or {}
    factoid_5w1h_edges: list[dict[str, str]] = []
    for n in nodes:
        for cb_target in _extract_cross_book_refs(n["content_markdown"], book_id):
            edges.append({"source": n["id"], "target": cb_target, "type": "CROSS_BOOK_REF"})
        for cat in n.get("categories") or []:
            edges.append({"source": n["id"], "target": f"category:{cat}", "type": "IN_CATEGORY"})
        for th in n.get("themes") or []:
            edges.append({"source": n["id"], "target": f"theme:{th}", "type": "HAS_THEME"})
        # ADR-012: Low-degree typed 5W+1H factoid edges (WHO/WHAT/WHERE/WHEN/WHY/HOW)
        f_edges = extract_factoid_5w1h_edges(n)
        factoid_5w1h_edges.extend(f_edges)
        edges.extend(f_edges)
        # Link chunk to authentic back-of-book Index topics mapped to its printed page(s)
        seen_topics: set[str] = set()
        for pg in n.get("pages") or []:
            for topic in page_topics_map.get(str(pg), []):
                slug = _slugify(topic)[:48]
                if slug and slug not in seen_topics:
                    seen_topics.add(slug)
                    edges.append({"source": n["id"], "target": f"topic:{slug}", "type": "INDEXED_UNDER"})

    # ADR-015: Sparse Inhibitory / Tension Edges (`DISJOINT_SIBLING` cliques + `CONTRASTS_WITH` homonym disambiguators)
    edges.extend(extract_inhibitory_tension_edges(nodes, factoid_5w1h_edges, book_map=book_map))

    # Emit SEE_ALSO edges discovered from back-of-book Index
    if book_map:
        for edge in book_map.get("see_also_edges") or []:
            src_l = str(edge.get("source", "")).lower()
            tgt_l = str(edge.get("target", "")).lower()
            src_id = title_lookup.get(src_l) or glossary_node_ids.get(src_l)
            tgt_id = title_lookup.get(tgt_l) or glossary_node_ids.get(tgt_l)
            if src_id and tgt_id and src_id != tgt_id:
                edges.append({"source": src_id, "target": tgt_id, "type": "SEE_ALSO"})

    return nodes, edges


# ======================================================================
# SQLite + FTS5 + 768-d Vector + NetworkX Knowledge Store & Agent API
# ======================================================================
class RulesKnowledgeBase:
    """
    Zero-server hybrid retrieval engine for AI D&D agents:
      - 768-d cosine similarity search (float32 NumPy matrix over SQLite blobs)
      - FTS5 BM25 keyword + metanym search
      - Reciprocal Rank Fusion (RRF) combining dense + lexical scores
      - 1-hop NetworkX graph expansion (automatically pulls referenced tables, glossary defs, & continuations)
    """

    def __init__(self, db_path: str | Path, embedder: Optional[Embedder768] = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or Embedder768()
        self.metanyms_cfg = load_metanyms_config()
        # Automatically load any discovered Index/Glossary metanyms from workspace/*/book_map.json
        ws_dir = Path(__file__).resolve().parent.parent / "workspace"
        if ws_dir.exists():
            for bm_path in sorted(ws_dir.glob("*/book_map.json")):
                try:
                    bm = json.loads(bm_path.read_text(encoding="utf-8"))
                    self.metanyms_cfg = merge_book_map_metanyms(self.metanyms_cfg, bm)
                except Exception:
                    pass
        self._init_db()

    _INITIALIZED_DBS: set[str] = set()
    _VEC_CACHE: dict[str, dict[str, Any]] = {}

    def _invalidate_cache(self) -> None:
        self._VEC_CACHE.pop(str(self.db_path.resolve()), None)

    def _get_vector_cache(self, conn: sqlite3.Connection) -> dict[str, Any]:
        """
        Lightweight in-memory cache of `(ids, book_ids, node_types, categories, themes, mat_f32)`.
        Avoids scanning megabytes of `content_markdown` from SQLite on every search call.
        """
        db_key = str(self.db_path.resolve())
        stat_sig = (self.db_path.stat().st_mtime_ns, self.db_path.stat().st_size) if self.db_path.exists() else (0, 0)
        cached = self._VEC_CACHE.get(db_key)
        if cached and cached["sig"] == stat_sig:
            return cached

        rows = conn.execute(
            "SELECT id, book_id, node_type, categories_json, themes_json, embedding FROM nodes"
        ).fetchall()
        ids: list[str] = []
        book_ids: list[str] = []
        node_types: list[str] = []
        categories: list[set[str]] = []
        themes: list[set[str]] = []
        vecs: list[np.ndarray] = []
        id_to_idx: dict[str, int] = {}

        for idx, r in enumerate(rows):
            ids.append(r["id"])
            id_to_idx[r["id"]] = idx
            book_ids.append(r["book_id"])
            node_types.append(r["node_type"])
            categories.append(set(json.loads(r["categories_json"]) if r["categories_json"] else []))
            themes.append(set(json.loads(r["themes_json"]) if r["themes_json"] else []))
            vecs.append(np.frombuffer(r["embedding"], dtype=np.float32))

        mat = np.vstack(vecs) if vecs else np.zeros((0, EMBED_DIM), dtype=np.float32)
        entry = {
            "sig": stat_sig,
            "ids": ids,
            "id_to_idx": id_to_idx,
            "book_ids": book_ids,
            "node_types": node_types,
            "categories": categories,
            "themes": themes,
            "mat": mat,
        }
        self._VEC_CACHE[db_key] = entry
        return entry

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        db_key = str(self.db_path.resolve())
        if db_key in self._INITIALIZED_DBS and self.db_path.exists():
            return
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS nodes (
                    id TEXT PRIMARY KEY,
                    book_id TEXT NOT NULL,
                    node_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    breadcrumb_json TEXT NOT NULL,
                    pages_json TEXT NOT NULL,
                    categories_json TEXT NOT NULL,
                    themes_json TEXT NOT NULL DEFAULT '[]',
                    metanyms_json TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    content_markdown TEXT NOT NULL,
                    structured_data_json TEXT,
                    citation_json TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    embedding BLOB NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
                    id UNINDEXED,
                    title,
                    breadcrumb,
                    categories,
                    metanyms,
                    intent,
                    content_markdown
                );
                CREATE TABLE IF NOT EXISTS edges (
                    source TEXT NOT NULL,
                    target TEXT NOT NULL,
                    rel_type TEXT NOT NULL,
                    PRIMARY KEY (source, target, rel_type)
                );
                """
            )
            # Safe schema migration if upgrading an older dnd_rules.db without themes_json
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(nodes)").fetchall()}
            if "themes_json" not in cols:
                conn.execute("ALTER TABLE nodes ADD COLUMN themes_json TEXT NOT NULL DEFAULT '[]'")
        self._INITIALIZED_DBS.add(db_key)

    def index_book(
        self,
        book_json: dict[str, Any],
        glossary: dict[str, str],
        book_map: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        nodes, edges = build_semantic_chunks(book_json, glossary, self.metanyms_cfg, book_map=book_map)
        book_id = book_json["book_id"]

        # Incremental Content-Hash Embedding Reuse: reuse existing 768-d BLOBs for unchanged chunks!
        # Drops Rebuild Index after 1-page edits from ~200s -> <1.5s (>100x faster on CPU Ollama!).
        target_model = self.embedder.model if self.embedder.online else "offline_hash_768_fallback"
        cached_blobs: dict[str, bytes] = {}
        with self._connect() as conn:
            for r in conn.execute(
                "SELECT title, content_markdown, embedding_model, embedding FROM nodes WHERE book_id = ? AND node_type NOT IN ('book_summary', 'chapter_summary', 'section_summary')",
                (book_id,),
            ).fetchall():
                if r["embedding_model"] == target_model and r["embedding"]:
                    ck = hashlib.sha256(f"{r['title']}\n{r['content_markdown']}".encode("utf-8")).hexdigest()
                    cached_blobs[ck] = r["embedding"]

        embed_models_used: set[str] = set()
        prepared: list[tuple[dict[str, Any], str, bytes]] = []
        to_embed_indices: list[int] = []
        to_embed_texts: list[str] = []
        reused_count = 0

        for idx, node in enumerate(nodes):
            ck = hashlib.sha256(f"{node['title']}\n{node['content_markdown']}".encode("utf-8")).hexdigest()
            hit = cached_blobs.get(ck)
            if hit is not None:
                prepared.append((node, target_model, hit))
                embed_models_used.add(target_model)
                reused_count += 1
            else:
                prepared.append((node, target_model, b""))
                to_embed_indices.append(idx)
                # ADR-011: Clean verbatim embeddings (zero stored synonym/metanym bloat -> prevents cosine hubness!)
                to_embed_texts.append(
                    f"{node['title']}\n"
                    f"Section: {' > '.join(node['breadcrumb'])}\n"
                    f"Intent: {node['intent']}\n"
                    f"{node['content_markdown'][:2500]}"
                )

        if to_embed_texts:
            vecs, model_name = self.embedder.embed_documents_batch(to_embed_texts, batch_size=32)
            embed_models_used.add(model_name)
            for pos, vec in zip(to_embed_indices, vecs):
                n_obj, _, _ = prepared[pos]
                prepared[pos] = (n_obj, model_name, vec.astype(np.float32).tobytes())

        with self._connect() as conn:
            # Clear ONLY prior Level-0 leaf rows for this book so Stage 3 Map-Reduce summary nodes survive Rebuild Index!
            old_ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM nodes WHERE book_id = ? AND node_type NOT IN ('book_summary', 'chapter_summary', 'section_summary')",
                    (book_id,),
                )
            ]
            if old_ids:
                # Batch in chunks of 400 so we never exceed SQLite's variable limit on huge books
                for i in range(0, len(old_ids), 400):
                    chunk = old_ids[i : i + 400]
                    placeholders = ",".join("?" for _ in chunk)
                    conn.execute(f"DELETE FROM nodes WHERE id IN ({placeholders})", chunk)
                    conn.execute(f"DELETE FROM nodes_fts WHERE id IN ({placeholders})", chunk)
                    conn.execute(
                        f"DELETE FROM edges WHERE rel_type != 'SUMMARIZES' AND (source IN ({placeholders}) OR target IN ({placeholders}))",
                        chunk + chunk,
                    )

            for node, model_name, vec_bytes in prepared:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO nodes (
                        id, book_id, node_type, title, breadcrumb_json, pages_json,
                        categories_json, themes_json, metanyms_json, intent, content_markdown,
                        structured_data_json, citation_json, embedding_model, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        node["id"],
                        node["book_id"],
                        node["node_type"],
                        node["title"],
                        json.dumps(node["breadcrumb"]),
                        json.dumps(node["pages"]),
                        json.dumps(node["categories"]),
                        json.dumps(node.get("themes") or []),
                        json.dumps(node["metanyms"]),
                        node["intent"],
                        node["content_markdown"],
                        json.dumps(node["structured_data"]) if node["structured_data"] is not None else None,
                        json.dumps(node["citation"]),
                        model_name,
                        vec_bytes,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO nodes_fts (id, title, breadcrumb, categories, metanyms, intent, content_markdown)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        node["id"],
                        node["title"],
                        " > ".join(node["breadcrumb"]),
                        " ".join(node["categories"] + (node.get("themes") or [])),
                        " ".join(node["metanyms"]),
                        node["intent"],
                        node["content_markdown"],
                    ),
                )

            for e in edges:
                conn.execute(
                    "INSERT OR IGNORE INTO edges (source, target, rel_type) VALUES (?, ?, ?)",
                    (e["source"], e["target"], e["type"]),
                )

        self._invalidate_cache()
        return {
            "book_id": book_id,
            "nodes_indexed": len(nodes),
            "embeddings_reused": reused_count,
            "embeddings_computed": len(to_embed_texts),
            "edges_indexed": len(edges),
            "embedding_dim": EMBED_DIM,
            "embedding_models": sorted(embed_models_used),
            "db_path": str(self.db_path),
        }

    # ------------------------------------------------------------------
    # Stage 3: Summary Pyramid Upsert & Dual-Speed Retrieval
    # ------------------------------------------------------------------
    SUMMARY_NODE_TYPES = ("book_summary", "chapter_summary", "section_summary")

    def get_leaf_nodes(self, book_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, node_type, title, pages_json FROM nodes WHERE book_id = ? AND node_type NOT IN ('book_summary', 'chapter_summary', 'section_summary')",
                (book_id,),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "node_type": r["node_type"],
                    "title": r["title"],
                    "pages": json.loads(r["pages_json"]) if r["pages_json"] else [],
                }
                for r in rows
            ]

    def upsert_summary_nodes(
        self,
        book_id: str,
        summary_nodes: list[dict[str, Any]],
        summary_edges: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Upserts Level 1/2/3 Map-Reduce summary nodes & SUMMARIZES edges without touching Level 0 leaves."""
        # Incremental Content-Hash Embedding Reuse for summaries too!
        target_model = self.embedder.model if self.embedder.online else "offline_hash_768_fallback"
        cached_blobs: dict[str, bytes] = {}
        with self._connect() as conn:
            for r in conn.execute(
                "SELECT title, content_markdown, embedding_model, embedding FROM nodes WHERE book_id = ? AND node_type IN ('book_summary', 'chapter_summary', 'section_summary')",
                (book_id,),
            ).fetchall():
                if r["embedding_model"] == target_model and r["embedding"]:
                    ck = hashlib.sha256(f"{r['title']}\n{r['content_markdown']}".encode("utf-8")).hexdigest()
                    cached_blobs[ck] = r["embedding"]

        embed_models_used: set[str] = set()
        prepared: list[tuple[dict[str, Any], str, bytes]] = []
        to_embed_indices: list[int] = []
        to_embed_texts: list[str] = []
        reused_count = 0

        for idx, node in enumerate(summary_nodes):
            ck = hashlib.sha256(f"{node['title']}\n{node.get('content_markdown') or ''}".encode("utf-8")).hexdigest()
            hit = cached_blobs.get(ck)
            if hit is not None:
                prepared.append((node, target_model, hit))
                embed_models_used.add(target_model)
                reused_count += 1
            else:
                prepared.append((node, target_model, b""))
                to_embed_indices.append(idx)
                # ADR-011: Clean verbatim summary embeddings (no static synonym stuffing)
                to_embed_texts.append(
                    f"Title: {node['title']}\n"
                    f"Section: {' > '.join(node.get('breadcrumb') or [])}\n"
                    f"Intent: {node.get('intent') or ''}\n"
                    f"Content:\n{(node.get('content_markdown') or '')[:3000]}"
                )

        if to_embed_texts:
            vecs, model_name = self.embedder.embed_documents_batch(to_embed_texts, batch_size=32)
            embed_models_used.add(model_name)
            for pos, vec in zip(to_embed_indices, vecs):
                n_obj, _, _ = prepared[pos]
                prepared[pos] = (n_obj, model_name, vec.astype(np.float32).tobytes())

        with self._connect() as conn:
            old_ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM nodes WHERE book_id = ? AND node_type IN ('book_summary', 'chapter_summary', 'section_summary')",
                    (book_id,),
                )
            ]
            if old_ids:
                placeholders = ",".join("?" for _ in old_ids)
                conn.execute(f"DELETE FROM nodes WHERE id IN ({placeholders})", old_ids)
                conn.execute(f"DELETE FROM nodes_fts WHERE id IN ({placeholders})", old_ids)
                conn.execute(f"DELETE FROM edges WHERE source IN ({placeholders}) OR target IN ({placeholders})", old_ids + old_ids)

            for node, model_name, vec_bytes in prepared:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO nodes (
                        id, book_id, node_type, title, breadcrumb_json, pages_json,
                        categories_json, themes_json, metanyms_json, intent, content_markdown,
                        structured_data_json, citation_json, embedding_model, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        node["id"],
                        book_id,
                        node["node_type"],
                        node["title"],
                        json.dumps(node.get("breadcrumb") or []),
                        json.dumps(node.get("pages") or []),
                        json.dumps(node.get("categories") or []),
                        json.dumps(node.get("themes") or []),
                        json.dumps(node.get("metanyms") or []),
                        node.get("intent") or "",
                        node.get("content_markdown") or "",
                        json.dumps(node["structured_data"]) if node.get("structured_data") is not None else None,
                        json.dumps(node.get("citation") or {}),
                        model_name,
                        vec_bytes,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO nodes_fts (id, title, breadcrumb, categories, metanyms, intent, content_markdown)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        node["id"],
                        node["title"],
                        " > ".join(node.get("breadcrumb") or []),
                        " ".join((node.get("categories") or []) + (node.get("themes") or [])),
                        " ".join(node.get("metanyms") or []),
                        node.get("intent") or "",
                        node.get("content_markdown") or "",
                    ),
                )

            for e in summary_edges:
                conn.execute(
                    "INSERT OR IGNORE INTO edges (source, target, rel_type) VALUES (?, ?, ?)",
                    (e["source"], e["target"], e["type"]),
                )

        self._invalidate_cache()
        return {
            "book_id": book_id,
            "summary_nodes_indexed": len(summary_nodes),
            "summary_edges_indexed": len(summary_edges),
            "embedding_models": sorted(embed_models_used),
        }

    # ------------------------------------------------------------------
    # Agent Query Interface (Fast Lane vs. Hierarchical Drill-Down)
    # ------------------------------------------------------------------
    def search_rules(
        self,
        query: str,
        categories: Optional[list[str]] = None,
        themes: Optional[list[str]] = None,
        book_id: Optional[str] = None,
        top_k: int = 5,
        expand_graph: bool = True,
        mode: str = "fast",
    ) -> list[dict[str, Any]]:
        """
        Hybrid 768-d Vector (cached NumPy matrix) + FTS5 BM25 + Metanym Expansion + Graph Traversal.
        Modes:
          - `fast` (default): Level 0 leaf nodes only (<25ms warm exact rule/table lookup)
          - `drill_down`: Level 1/2/3 Map-Reduce summary nodes + hydrated verbatim leaf drill-down
          - `all`: Searches across both summary and leaf nodes together
        """
        expanded_terms = _extract_metanyms(query, self.metanyms_cfg)
        q_enriched = f"{query} {' '.join(expanded_terms)}".strip()
        q_vec, _ = self.embedder.embed_query(q_enriched)

        with self._connect() as conn:
            vc = self._get_vector_cache(conn)
            total_n = len(vc["ids"])
            if total_n == 0:
                return []

            cat_set = set(categories) if categories else None
            theme_set = set(themes) if themes else None

            cand_indices: list[int] = []
            for idx in range(total_n):
                if book_id and vc["book_ids"][idx] != book_id:
                    continue
                nt = vc["node_types"][idx]
                if mode == "fast" and nt in self.SUMMARY_NODE_TYPES:
                    continue
                if mode == "drill_down" and nt not in self.SUMMARY_NODE_TYPES:
                    continue
                if cat_set and not (vc["categories"][idx] & cat_set):
                    continue
                if theme_set and not (vc["themes"][idx] & theme_set):
                    continue
                cand_indices.append(idx)

            # Graceful fallback if drill_down requested before summaries exist
            if not cand_indices and mode == "drill_down":
                for idx in range(total_n):
                    if book_id and vc["book_ids"][idx] != book_id:
                        continue
                    if cat_set and not (vc["categories"][idx] & cat_set):
                        continue
                    if theme_set and not (vc["themes"][idx] & theme_set):
                        continue
                    cand_indices.append(idx)

            if not cand_indices:
                return []

            # 2. Dense 768-d cosine similarity on cached float32 matrix (zero SQLite blob I/O!)
            idx_arr = np.asarray(cand_indices, dtype=np.int32)
            sims = vc["mat"][idx_arr] @ q_vec
            order = np.argsort(-sims)
            dense_ranks = {vc["ids"][cand_indices[int(i)]]: rank + 1 for rank, i in enumerate(order)}
            sim_scores = {vc["ids"][cand_indices[int(i)]]: float(sims[int(i)]) for i in range(len(cand_indices))}

            # 3. Lexical FTS5 BM25 ranking
            fts_tokens = [t for t in re.findall(r"[a-zA-Z0-9]+", q_enriched) if len(t) >= 2][:16]
            fts_ranks: dict[str, int] = {}
            if fts_tokens:
                fts_q = " OR ".join(fts_tokens)
                try:
                    fts_rows = conn.execute(
                        "SELECT id, bm25(nodes_fts) AS score FROM nodes_fts WHERE nodes_fts MATCH ? ORDER BY score LIMIT 50",
                        (fts_q,),
                    ).fetchall()
                    fts_ranks = {r["id"]: idx + 1 for idx, r in enumerate(fts_rows)}
                except sqlite3.OperationalError:
                    pass

            # 4. Reciprocal Rank Fusion (RRF)
            rrf_k = 60.0
            scored = []
            for idx in cand_indices:
                nid = vc["ids"][idx]
                score = 1.0 / (rrf_k + dense_ranks.get(nid, 999))
                if nid in fts_ranks:
                    score += 1.0 / (rrf_k + fts_ranks[nid])
                scored.append((score, nid))
            scored.sort(reverse=True)

            top_scored = scored[:top_k]
            top_ids = [nid for _, nid in top_scored]
            if not top_ids:
                return []

            # 5. Fetch ONLY the top-K full rows + 1-hop outgoing edges from SQLite!
            placeholders = ",".join("?" for _ in top_ids)
            top_rows = {
                r["id"]: r
                for r in conn.execute(f"SELECT * FROM nodes WHERE id IN ({placeholders})", top_ids).fetchall()
            }
            edges_by_src: dict[str, list[tuple[str, str]]] = {}
            child_ids_to_hydrate: set[str] = set()
            if expand_graph:
                for er in conn.execute(
                    f"SELECT source, target, rel_type FROM edges WHERE source IN ({placeholders})",
                    top_ids,
                ).fetchall():
                    if er["rel_type"] == "NEXT_IN_BOOK":
                        continue
                    edges_by_src.setdefault(er["source"], []).append((er["target"], er["rel_type"]))
                    if mode == "drill_down" and er["rel_type"] == "SUMMARIZES" and er["target"] in vc["id_to_idx"]:
                        child_ids_to_hydrate.add(er["target"])

            hydrated_children: dict[str, sqlite3.Row] = {}
            if child_ids_to_hydrate:
                c_list = list(child_ids_to_hydrate)[:120]
                c_ph = ",".join("?" for _ in c_list)
                hydrated_children = {
                    r["id"]: r
                    for r in conn.execute(
                        f"SELECT id, node_type, title, pages_json, content_markdown FROM nodes WHERE id IN ({c_ph})",
                        c_list,
                    ).fetchall()
                }

            results = []
            for score, nid in top_scored:
                r = top_rows.get(nid)
                if not r:
                    continue
                related = []
                drill_down_hits = []
                for nbr, rtype in edges_by_src.get(nid, []):
                    related.append({"id": nbr, "relation": rtype})
                    if mode == "drill_down" and rtype == "SUMMARIZES" and nbr in hydrated_children:
                        child = hydrated_children[nbr]
                        c_idx = vc["id_to_idx"][nbr]
                        c_sim = float(vc["mat"][c_idx] @ q_vec)
                        drill_down_hits.append(
                            {
                                "id": child["id"],
                                "node_type": child["node_type"],
                                "title": child["title"],
                                "pages": json.loads(child["pages_json"]),
                                "cosine_768": round(c_sim, 4),
                                "excerpt": (child["content_markdown"] or "")[:280],
                            }
                        )
                if drill_down_hits:
                    drill_down_hits.sort(key=lambda x: x["cosine_768"], reverse=True)
                results.append(
                    {
                        "id": nid,
                        "book_id": r["book_id"],
                        "score": round(score, 5),
                        "cosine_768": round(sim_scores.get(nid, 0.0), 4),
                        "node_type": r["node_type"],
                        "title": r["title"],
                        "breadcrumb": json.loads(r["breadcrumb_json"]),
                        "pages": json.loads(r["pages_json"]),
                        "categories": json.loads(r["categories_json"]),
                        "themes": json.loads(r["themes_json"]) if "themes_json" in r.keys() and r["themes_json"] else [],
                        "metanyms": json.loads(r["metanyms_json"]),
                        "intent": r["intent"],
                        "citation": json.loads(r["citation_json"]),
                        "content_markdown": r["content_markdown"],
                        "structured_data": json.loads(r["structured_data_json"]) if r["structured_data_json"] else None,
                        "related_nodes": related,
                        "drill_down": drill_down_hits[:6],
                    }
                )
            return results

    def hierarchical_drill_down(
        self,
        query: str,
        *,
        book_ids: Optional[list[str]] = None,
        themes: Optional[list[str]] = None,
        categories: Optional[list[str]] = None,
        top_books: int = 3,
        top_chapters: int = 4,
        top_sections: int = 6,
        top_blocks: int = 12,
    ) -> dict[str, Any]:
        """
        True Top-Down Pyramid Drill-Down (`Book -> Chapter -> Section -> Page -> Block`)
        reusing a single 768-d query embedding + FTS5 BM25 + Theme/Metanym sifting (<40ms).

        Handles mixed corpora seamlessly:
          - Books WITH Level 1/2/3 summaries walk `book_summary -> chapter_summary -> section_summary -> leaf blocks`
            via `SUMMARIZES` edges (blending hierarchical lineage with direct cosine/BM25 relevance).
          - Books WITHOUT summaries yet contribute directly via Level 0 leaf blocks so partial ingests work immediately.
        """
        expanded_terms = _extract_metanyms(query, self.metanyms_cfg)
        q_enriched = f"{query} {' '.join(expanded_terms)}".strip()
        q_vec, _ = self.embedder.embed_query(q_enriched)

        allowed_books = {b.strip().lower() for b in (book_ids or []) if b and b.strip()} or None
        theme_set = {t.strip().lower() for t in (themes or []) if t and t.strip()} or None
        cat_set = {c.strip().lower() for c in (categories or []) if c and c.strip()} or None

        with self._connect() as conn:
            vc = self._get_vector_cache(conn)
            total_n = len(vc["ids"])
            if total_n == 0:
                return {
                    "used_pyramid": False,
                    "books": [],
                    "chapters": [],
                    "sections": [],
                    "blocks": [],
                    "related_notes": [],
                    "printed_to_pdf": {},
                }

            # 1. Single-pass 768-d cosine across all allowed nodes
            cand_indices = [
                idx
                for idx in range(total_n)
                if (not allowed_books or (vc["book_ids"][idx] or "").lower() in allowed_books)
            ]
            if not cand_indices:
                return {
                    "used_pyramid": False,
                    "books": [],
                    "chapters": [],
                    "sections": [],
                    "blocks": [],
                    "related_notes": [],
                    "printed_to_pdf": {},
                }

            idx_arr = np.asarray(cand_indices, dtype=np.int32)
            sims = vc["mat"][idx_arr] @ q_vec
            sim_by_id = {vc["ids"][cand_indices[i]]: float(sims[i]) for i in range(len(cand_indices))}

            # 2. Single-pass FTS5 BM25 (OR query + exact multi-word phrase match bonus!)
            _fts_stop = {"tell", "me", "about", "what", "is", "are", "the", "a", "an", "how", "does", "do", "show", "give", "list", "for", "my", "of", "in", "on", "to", "details", "more"}
            fts_tokens = [t for t in re.findall(r"[a-zA-Z0-9]+", q_enriched) if len(t) >= 2][:16]
            raw_content_toks = [t for t in re.findall(r"[a-zA-Z0-9]+", query.lower()) if len(t) >= 2 and t not in _fts_stop]
            fts_rank_by_id: dict[str, int] = {}
            fts_phrase_ids: set[str] = set()
            if fts_tokens:
                fts_q = " OR ".join(fts_tokens)
                try:
                    fts_rows = conn.execute(
                        "SELECT id, bm25(nodes_fts) AS score FROM nodes_fts WHERE nodes_fts MATCH ? ORDER BY score LIMIT 120",
                        (fts_q,),
                    ).fetchall()
                    fts_rank_by_id = {r["id"]: rank + 1 for rank, r in enumerate(fts_rows)}
                except sqlite3.OperationalError:
                    pass
            # Exact phrase FTS5 probe for 2..4 word entity names (e.g. `"magic missile"`, `"cure serious wounds"`)
            if 2 <= len(raw_content_toks) <= 4:
                phrase_str = " ".join(raw_content_toks)
                try:
                    p_rows = conn.execute(
                        "SELECT id FROM nodes_fts WHERE nodes_fts MATCH ? ORDER BY bm25(nodes_fts) LIMIT 25",
                        (f'"{phrase_str}"',),
                    ).fetchall()
                    fts_phrase_ids = {r["id"] for r in p_rows}
                except sqlite3.OperationalError:
                    pass

            # Helper: composite relevance score for any node_id (cosine + FTS + exact phrase + theme/category boost)
            def _node_score(nid: str, extra_boost: float = 0.0) -> float:
                sc = max(0.0, sim_by_id.get(nid, 0.0))
                if nid in fts_rank_by_id:
                    sc += 0.35 / (1.0 + 0.12 * fts_rank_by_id[nid])
                if nid in fts_phrase_ids:
                    sc += 0.55
                vidx = vc["id_to_idx"].get(nid)
                if vidx is not None:
                    if theme_set and (vc["themes"][vidx] & theme_set):
                        sc += 0.14
                    if cat_set and (vc["categories"][vidx] & cat_set):
                        sc += 0.10
                return sc + extra_boost

            # 3. Load SUMMARIZES hierarchy edges once
            sum_children: dict[str, list[str]] = {}
            sum_parents: dict[str, list[str]] = {}
            for er in conn.execute("SELECT source, target FROM edges WHERE rel_type = 'SUMMARIZES'").fetchall():
                src, tgt = er["source"], er["target"]
                if src in sim_by_id and tgt in sim_by_id:
                    sum_children.setdefault(src, []).append(tgt)
                    sum_parents.setdefault(tgt, []).append(src)

            # Partition candidates by tier
            l3_books = [vc["ids"][i] for i in cand_indices if vc["node_types"][i] == "book_summary"]
            l2_chapters = [vc["ids"][i] for i in cand_indices if vc["node_types"][i] == "chapter_summary"]
            l1_sections = [vc["ids"][i] for i in cand_indices if vc["node_types"][i] == "section_summary"]
            l0_leaves = [vc["ids"][i] for i in cand_indices if vc["node_types"][i] not in self.SUMMARY_NODE_TYPES]

            used_pyramid = bool(l3_books or l2_chapters or l1_sections)

            # Tier 3: Rank Book Briefs
            book_scored = sorted((( _node_score(nid), nid) for nid in l3_books), reverse=True)[:top_books]
            selected_book_ids = [nid for _, nid in book_scored]
            book_score_map = {nid: sc for sc, nid in book_scored}

            # Tier 2: Walk SUMMARIZES from top books + blend direct chapter hits
            ch_pool: set[str] = set()
            for bid_node in selected_book_ids:
                for cid in sum_children.get(bid_node, []):
                    if cid in sim_by_id:
                        ch_pool.add(cid)
            # Also include top direct chapter matches so specific chapters in lower-ranked books aren't missed
            direct_ch = sorted(((_node_score(nid), nid) for nid in l2_chapters), reverse=True)[: top_chapters + 2]
            for _, cid in direct_ch:
                ch_pool.add(cid)

            ch_scored_list: list[tuple[float, str]] = []
            for cid in ch_pool:
                parent_bonus = max((book_score_map.get(p, 0.0) * 0.22 for p in sum_parents.get(cid, [])), default=0.0)
                ch_scored_list.append((_node_score(cid, parent_bonus), cid))
            ch_scored_list.sort(reverse=True)
            ch_scored = ch_scored_list[:top_chapters]
            selected_ch_ids = [nid for _, nid in ch_scored]
            ch_score_map = {nid: sc for sc, nid in ch_scored}

            # Tier 1: Walk SUMMARIZES from top chapters + blend direct section hits
            sec_pool: set[str] = set()
            for cid in selected_ch_ids:
                for sid in sum_children.get(cid, []):
                    if sid in sim_by_id:
                        sec_pool.add(sid)
            direct_sec = sorted(((_node_score(nid), nid) for nid in l1_sections), reverse=True)[: top_sections + 2]
            for _, sid in direct_sec:
                sec_pool.add(sid)

            sec_scored_list: list[tuple[float, str]] = []
            for sid in sec_pool:
                parent_bonus = max((ch_score_map.get(p, 0.0) * 0.25 for p in sum_parents.get(sid, [])), default=0.0)
                sec_scored_list.append((_node_score(sid, parent_bonus), sid))
            sec_scored_list.sort(reverse=True)
            sec_scored = sec_scored_list[:top_sections]
            selected_sec_ids = [nid for _, nid in sec_scored]
            sec_score_map = {nid: sc for sc, nid in sec_scored}

            # Tier 0: Walk SUMMARIZES from top sections down to exact Level-0 blocks/tables
            # AND blend top direct Level-0 hits (handles books without summaries yet & pinpoint exact spells/tables!)
            leaf_pool: set[str] = set()
            for sid in selected_sec_ids:
                for lid in sum_children.get(sid, []):
                    if lid in sim_by_id:
                        leaf_pool.add(lid)
            direct_leaves = sorted(((_node_score(nid), nid) for nid in l0_leaves), reverse=True)[: max(top_blocks + 6, 16)]
            for _, lid in direct_leaves:
                leaf_pool.add(lid)

            leaf_scored_list: list[tuple[float, str]] = []
            for lid in leaf_pool:
                parent_bonus = max((sec_score_map.get(p, 0.0) * 0.25 for p in sum_parents.get(lid, [])), default=0.0)
                leaf_scored_list.append((_node_score(lid, parent_bonus), lid))
            leaf_scored_list.sort(reverse=True)
            leaf_scored = leaf_scored_list[:top_blocks]
            selected_leaf_ids = [nid for _, nid in leaf_scored]

            # Build printed_page -> pdf_page map per book from indexed leaf citations (accurate offset!)
            printed_to_pdf: dict[str, dict[int, int]] = {}
            book_filter_sql = ""
            book_params: list[Any] = []
            if allowed_books:
                ph_b = ",".join("?" for _ in allowed_books)
                book_filter_sql = f" AND LOWER(book_id) IN ({ph_b})"
                book_params = list(allowed_books)
            for row_m in conn.execute(
                f"SELECT book_id, pages_json, citation_json FROM nodes WHERE node_type NOT IN ('book_summary', 'chapter_summary', 'section_summary'){book_filter_sql}",
                book_params,
            ).fetchall():
                bk = (row_m["book_id"] or "").lower()
                try:
                    cit = json.loads(row_m["citation_json"] or "{}")
                    pages_l = json.loads(row_m["pages_json"] or "[]")
                except Exception:
                    continue
                pdf_p = cit.get("pdf_page")
                if not isinstance(pdf_p, int) and isinstance(cit.get("pdf_pages"), list) and cit["pdf_pages"]:
                    pdf_p = cit["pdf_pages"][0]
                pr_p = cit.get("printed_page")
                if not isinstance(pr_p, int) and pages_l:
                    pr_p = pages_l[0]
                if isinstance(pr_p, int) and isinstance(pdf_p, int) and pr_p > 0 and pdf_p > 0:
                    printed_to_pdf.setdefault(bk, {}).setdefault(pr_p, pdf_p)

            def _map_pages_to_pdf(bk: str, printed_pages: list[Any], citation: dict[str, Any]) -> list[int]:
                out: list[int] = []
                if isinstance(citation.get("pdf_pages"), list):
                    out.extend(int(p) for p in citation["pdf_pages"] if isinstance(p, int) and p > 0)
                if isinstance(citation.get("pdf_page"), int) and citation["pdf_page"] > 0:
                    out.append(int(citation["pdf_page"]))
                if out:
                    return sorted(set(out))
                pmap = printed_to_pdf.get(bk.lower()) or {}
                # Compute median offset fallback for this book if a specific printed page wasn't directly mapped
                median_off = 0
                if pmap:
                    offs = sorted(pdf_v - pr_v for pr_v, pdf_v in pmap.items())
                    median_off = offs[len(offs) // 2]
                for p in printed_pages or []:
                    if isinstance(p, int) and p > 0:
                        out.append(pmap.get(p, max(1, p + median_off)))
                return sorted(set(out))

            # Hydrate full rows for all selected nodes across all 4 tiers in one query
            all_needed = list(dict.fromkeys(selected_book_ids + selected_ch_ids + selected_sec_ids + selected_leaf_ids))
            rows_by_id: dict[str, sqlite3.Row] = {}
            if all_needed:
                ph = ",".join("?" for _ in all_needed)
                rows_by_id = {
                    r["id"]: r
                    for r in conn.execute(f"SELECT * FROM nodes WHERE id IN ({ph})", all_needed).fetchall()
                }

            # Hydrate 1-hop non-SUMMARIZES graph neighbors for top 6 leaf blocks
            related_notes: list[dict[str, Any]] = []
            if selected_leaf_ids:
                top_l = selected_leaf_ids[:6]
                ph_l = ",".join("?" for _ in top_l)
                nbr_edges = conn.execute(
                    f"SELECT source, target, rel_type FROM edges WHERE source IN ({ph_l}) AND rel_type NOT IN ('SUMMARIZES', 'NEXT_IN_BOOK')",
                    top_l,
                ).fetchall()
                nbr_ids = list(dict.fromkeys(e["target"] for e in nbr_edges if e["target"] not in rows_by_id))[:12]
                nbr_rows: dict[str, sqlite3.Row] = {}
                if nbr_ids:
                    ph_n = ",".join("?" for _ in nbr_ids)
                    nbr_rows = {
                        r["id"]: r
                        for r in conn.execute(f"SELECT * FROM nodes WHERE id IN ({ph_n})", nbr_ids).fetchall()
                    }
                seen_nbr: set[str] = set()
                for e in nbr_edges:
                    tgt = e["target"]
                    if tgt in seen_nbr:
                        continue
                    nr = nbr_rows.get(tgt) or rows_by_id.get(tgt)
                    if not nr:
                        continue
                    nbk = (nr["book_id"] or "").lower()
                    if allowed_books and nbk not in allowed_books:
                        continue
                    seen_nbr.add(tgt)
                    cit_n = json.loads(nr["citation_json"] or "{}")
                    pr_n = json.loads(nr["pages_json"] or "[]")
                    related_notes.append(
                        {
                            "id": tgt,
                            "source_id": e["source"],
                            "book_id": nbk,
                            "node_type": nr["node_type"],
                            "title": nr["title"],
                            "relation": e["rel_type"],
                            "printed_pages": pr_n,
                            "pdf_pages": _map_pages_to_pdf(nbk, pr_n, cit_n),
                            "snippet": (nr["content_markdown"] or "")[:500],
                        }
                    )

            def _pack_tier(scored_pairs: list[tuple[float, str]], max_md: int = 1200) -> list[dict[str, Any]]:
                packed: list[dict[str, Any]] = []
                for sc, nid in scored_pairs:
                    r = rows_by_id.get(nid)
                    if not r:
                        continue
                    bk = (r["book_id"] or "").lower()
                    cit = json.loads(r["citation_json"] or "{}")
                    pr_pages = json.loads(r["pages_json"] or "[]")
                    pdf_pages = _map_pages_to_pdf(bk, pr_pages, cit)
                    # Backfill pages for older mid-page summary nodes from SUMMARIZES children or parent chapter
                    if not pdf_pages and r["node_type"] in self.SUMMARY_NODE_TYPES:
                        inh: list[int] = []
                        for rel_id in sum_children.get(nid, [])[:12] + sum_parents.get(nid, [])[:2]:
                            rr = rows_by_id.get(rel_id)
                            if rr:
                                rcit = json.loads(rr["citation_json"] or "{}")
                                rpr = json.loads(rr["pages_json"] or "[]")
                                inh.extend(_map_pages_to_pdf(bk, rpr, rcit))
                        if inh:
                            pdf_pages = sorted(set(inh))[:8]
                    sd = json.loads(r["structured_data_json"]) if r["structured_data_json"] else None
                    packed.append(
                        {
                            "id": nid,
                            "book_id": bk,
                            "node_type": r["node_type"],
                            "title": r["title"],
                            "score": round(sc, 4),
                            "cosine_768": round(sim_by_id.get(nid, 0.0), 4),
                            "breadcrumb": json.loads(r["breadcrumb_json"] or "[]"),
                            "printed_pages": pr_pages,
                            "pdf_pages": pdf_pages,
                            "categories": json.loads(r["categories_json"] or "[]"),
                            "themes": json.loads(r["themes_json"]) if "themes_json" in r.keys() and r["themes_json"] else [],
                            "intent": r["intent"] or "",
                            "content_markdown": (r["content_markdown"] or "")[:max_md],
                            "structured_data": sd,
                            "parent_ids": sum_parents.get(nid, []),
                            "child_ids": sum_children.get(nid, [])[:24],
                        }
                    )
                return packed

            return {
                "used_pyramid": used_pyramid,
                "books": _pack_tier(book_scored, max_md=1000),
                "chapters": _pack_tier(ch_scored, max_md=1200),
                "sections": _pack_tier(sec_scored, max_md=1200),
                "blocks": _pack_tier(leaf_scored, max_md=2600),
                "related_notes": related_notes[:8],
                "printed_to_pdf": printed_to_pdf,
            }

    def add_inhibitory_edge(self, source_id: str, target_id: str, rel_type: str = "OVERRIDES") -> None:
        """
        Registers an explicit sparse inhibitory / tension edge (`OVERRIDES`, `INHIBITS`,
        `DISJOINT_SIBLING`, or `CONTRASTS_WITH`) into SQLite `edges` (ADR-015).
        Used for World House Rules overriding RAW rules, mechanical immunities, and errata.
        """
        if rel_type not in ("OVERRIDES", "INHIBITS", "DISJOINT_SIBLING", "CONTRASTS_WITH"):
            raise ValueError(f"Unsupported inhibitory rel_type: {rel_type}")
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO edges (source, target, rel_type) VALUES (?, ?, ?)",
                (source_id, target_id, rel_type),
            )

    def get_node_detail(self, node_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
            if not r:
                return None
            out_e = [
                {"id": e["target"], "relation": e["rel_type"], "direction": "out"}
                for e in conn.execute("SELECT target, rel_type FROM edges WHERE source = ?", (node_id,))
            ]
            in_e = [
                {"id": e["source"], "relation": e["rel_type"], "direction": "in"}
                for e in conn.execute("SELECT source, rel_type FROM edges WHERE target = ?", (node_id,))
            ]
            return {
                "id": r["id"],
                "book_id": r["book_id"],
                "node_type": r["node_type"],
                "title": r["title"],
                "breadcrumb": json.loads(r["breadcrumb_json"]),
                "pages": json.loads(r["pages_json"]),
                "categories": json.loads(r["categories_json"]),
                "themes": json.loads(r["themes_json"]) if r["themes_json"] else [],
                "metanyms": json.loads(r["metanyms_json"]),
                "intent": r["intent"],
                "citation": json.loads(r["citation_json"]),
                "content_markdown": r["content_markdown"],
                "structured_data": json.loads(r["structured_data_json"]) if r["structured_data_json"] else None,
                "neighbors": (out_e + in_e)[:40],
            }

    def get_graph_subgraph(
        self,
        *,
        book_id: Optional[str] = None,
        node_types: Optional[list[str]] = None,
        edge_types: Optional[list[str]] = None,
        query: Optional[str] = None,
        center_id: Optional[str] = None,
        depth: int = 2,
        limit: int = 280,
        include_taxonomy_hubs: bool = True,
        include_3d_pca: bool = True,
    ) -> dict[str, Any]:
        """
        Returns a browser-ready `{nodes, links, meta}` subgraph for the 2D and 3D Graph Explorers,
        optionally projecting real 768-d embeddings to 3D `(pca_x, pca_y, pca_z)` via fast NumPy SVD.
        """
        with self._connect() as conn:
            sql = "SELECT id, book_id, node_type, title, breadcrumb_json, pages_json, categories_json, themes_json, intent, citation_json, embedding FROM nodes"
            params: list[Any] = []
            if book_id:
                sql += " WHERE book_id = ?"
                params.append(book_id)
            rows = conn.execute(sql, params).fetchall()
            edge_rows = conn.execute("SELECT source, target, rel_type FROM edges").fetchall()

        if not rows:
            return {"nodes": [], "links": [], "meta": {"total_db_nodes": 0, "books": [], "node_types": [], "edge_types": []}}

        all_books = sorted({r["book_id"] for r in rows})
        all_ntypes = sorted({r["node_type"] for r in rows})
        row_by_id = {r["id"]: r for r in rows}

        # Filter candidate rows by node_types
        filtered = [r for r in rows if (not node_types or r["node_type"] in node_types)]

        # Optional semantic query or ego-center prioritization
        selected_ids: set[str] = set()
        if center_id and center_id in row_by_id:
            adj: dict[str, set[str]] = {}
            for e in edge_rows:
                adj.setdefault(e["source"], set()).add(e["target"])
                adj.setdefault(e["target"], set()).add(e["source"])
            frontier = {center_id}
            visited = {center_id}
            for _ in range(max(1, min(3, depth))):
                nxt: set[str] = set()
                for u in frontier:
                    for v in adj.get(u, ()):
                        if v in row_by_id and v not in visited:
                            visited.add(v)
                            nxt.add(v)
                            if len(visited) >= limit:
                                break
                    if len(visited) >= limit:
                        break
                frontier = nxt
                if len(visited) >= limit:
                    break
            selected_ids = visited
        elif query and query.strip():
            ql = query.strip().lower()
            scored_q: list[tuple[float, str]] = []
            for r in filtered:
                t = (r["title"] or "").lower()
                bc = (r["breadcrumb_json"] or "").lower()
                cats = (r["categories_json"] or "").lower()
                ths = (r["themes_json"] or "").lower()
                s = 0.0
                if ql in t:
                    s += 3.0
                if ql in bc or ql in cats or ql in ths:
                    s += 1.5
                if s > 0:
                    scored_q.append((s, r["id"]))
            # Also try vector match if embedder is online
            if self.embedder.online and len(filtered) > 0:
                try:
                    q_vec, _ = self.embedder.embed_query(query)
                    mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in filtered])
                    sims = mat @ q_vec
                    top_idx = np.argsort(-sims)[: max(30, min(limit, 120))]
                    for i in top_idx:
                        scored_q.append((float(sims[i]) * 2.0, filtered[int(i)]["id"]))
                except Exception:
                    pass
            agg: dict[str, float] = {}
            for s, nid in scored_q:
                agg[nid] = max(agg.get(nid, 0.0), s)
            ranked = sorted(agg.items(), key=lambda x: x[1], reverse=True)[:limit]
            selected_ids = {nid for nid, _ in ranked}
        else:
            # Prioritize high-level summaries, maps, tables, and evenly sampled rules up to `limit`
            priority_order = {
                "book_summary": 0,
                "chapter_summary": 1,
                "section_summary": 2,
                "map": 3,
                "diagram": 4,
                "table": 5,
                "rule": 6,
                "illustration": 7,
                "glossary_term": 8,
            }
            ordered = sorted(filtered, key=lambda r: (priority_order.get(r["node_type"], 9), r["id"]))
            selected_ids = {r["id"] for r in ordered[:limit]}

        sel_rows = [row_by_id[nid] for nid in selected_ids if nid in row_by_id]

        # Fast 3D PCA projection of real 768-d vectors via centered SVD
        pca_coords: dict[str, tuple[float, float, float]] = {}
        if include_3d_pca and len(sel_rows) >= 3:
            try:
                mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in sel_rows])
                mat_c = mat - mat.mean(axis=0, keepdims=True)
                u, s, _ = np.linalg.svd(mat_c, full_matrices=False)
                k = min(3, u.shape[1])
                proj = u[:, :k] * s[:k]
                if k < 3:
                    proj = np.pad(proj, ((0, 0), (0, 3 - k)))
                max_abs = float(np.max(np.abs(proj))) or 1.0
                proj = (proj / max_abs) * 260.0
                for idx, r in enumerate(sel_rows):
                    pca_coords[r["id"]] = (round(float(proj[idx, 0]), 2), round(float(proj[idx, 1]), 2), round(float(proj[idx, 2]), 2))
            except Exception:
                pass

        # Assemble output nodes
        nodes_out: dict[str, dict[str, Any]] = {}
        links_out: list[dict[str, Any]] = []
        seen_links: set[tuple[str, str, str]] = set()

        def add_link(src: str, tgt: str, rtype: str) -> None:
            if edge_types and rtype not in edge_types:
                return
            if src == tgt:
                return
            key = (src, tgt, rtype)
            if key not in seen_links:
                seen_links.add(key)
                links_out.append({"source": src, "target": tgt, "type": rtype})

        for r in sel_rows:
            nid = r["id"]
            cats = json.loads(r["categories_json"]) if r["categories_json"] else []
            ths = json.loads(r["themes_json"]) if r["themes_json"] else []
            px, py, pz = pca_coords.get(nid, (0.0, 0.0, 0.0))
            nodes_out[nid] = {
                "id": nid,
                "book_id": r["book_id"],
                "node_type": r["node_type"],
                "title": r["title"],
                "pages": json.loads(r["pages_json"]) if r["pages_json"] else [],
                "categories": cats,
                "themes": ths,
                "intent": r["intent"],
                "citation": json.loads(r["citation_json"]) if r["citation_json"] else {},
                "pca_x": px,
                "pca_y": py,
                "pca_z": pz,
                "degree": 0,
            }

        # Wire real DB edges between selected nodes (skip noisy sequential NEXT_IN_BOOK unless explicitly requested)
        allow_next = bool(edge_types and "NEXT_IN_BOOK" in edge_types)
        for e in edge_rows:
            src, tgt, rtype = e["source"], e["target"], e["rel_type"]
            if rtype == "NEXT_IN_BOOK" and not allow_next:
                continue
            if src in nodes_out and tgt in nodes_out:
                add_link(src, tgt, rtype)
            elif include_taxonomy_hubs and src in nodes_out and rtype in ("IN_CATEGORY", "HAS_THEME", "CROSS_BOOK_REF"):
                if tgt not in nodes_out:
                    hub_type = "category" if rtype == "IN_CATEGORY" else ("theme" if rtype == "HAS_THEME" else "cross_book")
                    hub_label = tgt.split(":", 1)[-1].replace("_", " ").title()
                    nodes_out[tgt] = {
                        "id": tgt,
                        "book_id": "corpus",
                        "node_type": hub_type,
                        "title": hub_label,
                        "pages": [],
                        "categories": [],
                        "themes": [],
                        "intent": f"{hub_type.title()} hub '{hub_label}'.",
                        "citation": {},
                        "pca_x": 0.0,
                        "pca_y": 0.0,
                        "pca_z": 0.0,
                        "degree": 0,
                    }
                add_link(src, tgt, rtype)

        # Materialize Book / Category / Theme hubs from node attributes when include_taxonomy_hubs=True
        if include_taxonomy_hubs:
            for r in sel_rows:
                nid = r["id"]
                cats = json.loads(r["categories_json"]) if r["categories_json"] else []
                ths = json.loads(r["themes_json"]) if r["themes_json"] else []
                for c in cats[:2]:
                    hid = f"category:{c}"
                    if hid not in nodes_out:
                        nodes_out[hid] = {
                            "id": hid,
                            "book_id": "corpus",
                            "node_type": "category",
                            "title": c.replace("_", " ").title(),
                            "pages": [],
                            "categories": [c],
                            "themes": [],
                            "intent": f"Category concept hub: {c.replace('_', ' ')}.",
                            "citation": {},
                            "pca_x": 0.0,
                            "pca_y": 0.0,
                            "pca_z": 0.0,
                            "degree": 0,
                        }
                    add_link(nid, hid, "IN_CATEGORY")
                for th in ths[:2]:
                    tid = f"theme:{_slugify(th)}"
                    if tid not in nodes_out:
                        nodes_out[tid] = {
                            "id": tid,
                            "book_id": "corpus",
                            "node_type": "theme",
                            "title": th.replace("_", " ").title(),
                            "pages": [],
                            "categories": [],
                            "themes": [th],
                            "intent": f"Gameplay theme hub: {th.replace('_', ' ')}.",
                            "citation": {},
                            "pca_x": 0.0,
                            "pca_y": 0.0,
                            "pca_z": 0.0,
                            "degree": 0,
                        }
                    add_link(nid, tid, "HAS_THEME")

        # Place virtual hub nodes at the centroid of their connected neighbors in 3D PCA space!
        if include_3d_pca:
            hub_nbrs: dict[str, list[str]] = {}
            for lk in links_out:
                s_id, t_id = lk["source"], lk["target"]
                if nodes_out.get(t_id, {}).get("node_type") in ("category", "theme", "cross_book") and s_id in pca_coords:
                    hub_nbrs.setdefault(t_id, []).append(s_id)
            for hid, nbrs in hub_nbrs.items():
                xs = [pca_coords[n][0] for n in nbrs]
                ys = [pca_coords[n][1] for n in nbrs]
                zs = [pca_coords[n][2] for n in nbrs]
                nodes_out[hid]["pca_x"] = round(sum(xs) / len(xs), 2)
                nodes_out[hid]["pca_y"] = round(sum(ys) / len(ys), 2)
                nodes_out[hid]["pca_z"] = round(sum(zs) / len(zs), 2)

        # Compute node degrees
        for lk in links_out:
            if lk["source"] in nodes_out:
                nodes_out[lk["source"]]["degree"] += 1
            if lk["target"] in nodes_out:
                nodes_out[lk["target"]]["degree"] += 1

        used_edge_types = sorted({lk["type"] for lk in links_out})
        return {
            "nodes": list(nodes_out.values()),
            "links": links_out,
            "meta": {
                "total_db_nodes": len(rows),
                "returned_nodes": len(nodes_out),
                "returned_links": len(links_out),
                "books": all_books,
                "node_types": sorted({n["node_type"] for n in nodes_out.values()}),
                "edge_types": used_edge_types,
            },
        }

    def load_graph(self) -> nx.DiGraph:
        G = nx.DiGraph()
        with self._connect() as conn:
            for r in conn.execute("SELECT id, node_type, title FROM nodes"):
                G.add_node(r["id"], node_type=r["node_type"], title=r["title"])
            for e in conn.execute("SELECT source, target, rel_type FROM edges"):
                G.add_edge(e["source"], e["target"], rel_type=e["rel_type"])
        return G


# ======================================================================
# Helpers
# ======================================================================
def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "item"


def _classify_categories(text: str, cfg: dict[str, Any]) -> list[str]:
    low = text.lower()
    hits: list[tuple[int, str]] = []
    for cat, kws in cfg.get("category_keywords", {}).items():
        count = sum(1 for kw in kws if kw in low)
        if count > 0:
            hits.append((count, cat))
    hits.sort(reverse=True)
    return [c for _, c in hits[:3]] or ["core_mechanics"]


def _classify_themes(text: str, cfg: dict[str, Any]) -> list[str]:
    low = text.lower()
    hits: list[tuple[int, str]] = []
    for theme, kws in cfg.get("theme_keywords", {}).items():
        count = sum(1 for kw in kws if kw in low)
        if count > 0:
            hits.append((count, theme))
    hits.sort(reverse=True)
    return [t for _, t in hits[:3]]


def _extract_metanyms(text: str, cfg: dict[str, Any]) -> list[str]:
    low = text.lower()
    found: set[str] = set()
    for canonical, aliases in cfg.get("metanyms", {}).items():
        matched = False
        for a in aliases:
            al = a.lower()
            # Use word-boundary matching for short alphabetic tokens (e.g., "ac", "hd", "gp")
            # so "ac" never false-matches "character"!
            if re.match(r"^[a-z0-9]+$", al) and len(al) <= 4:
                if re.search(rf"\b{re.escape(al)}\b", low):
                    matched = True
                    break
            elif al in low:
                matched = True
                break
        if matched:
            found.add(canonical)
            found.update(aliases[:5])
    return sorted(found)


def _infer_intent(node_type: str, title: str, breadcrumb: list[str], text: str) -> str:
    ctx = " > ".join(breadcrumb) if breadcrumb else title
    if node_type == "table":
        return f"Lookup or roll structured D&D table '{title}' ({ctx})."
    if node_type == "diagram":
        return f"Traverse DOT flowchart or rules diagram '{title}' ({ctx})."
    if node_type == "map":
        return f"Navigate structured dungeon/tactical map '{title}' ({ctx})."
    if node_type == "illustration":
        return f"Visual reference illustration for '{ctx}'."
    return f"Rules and guidance for '{title}' ({ctx})."
