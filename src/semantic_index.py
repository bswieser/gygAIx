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

from src.book_cursor import OllamaClient, extract_inline_subtopic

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
                "structured_data": None,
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

        for blk in pdoc.get("blocks", []):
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
                    blk.get("structured_table")
                    if role == "table"
                    else (blk.get("structured_visual") or {"asset_path": blk.get("asset_path"), "visual_type": role})
                )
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
                        "intent": _infer_intent(role, title, blk.get("breadcrumb", []), md),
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

            # Caption / Footnote attaches to its parent table/illustration node if already created
            if role in ("caption", "footnote") and blk.get("relates_to") in block_to_node:
                parent_nid = block_to_node[blk["relates_to"]]
                for n in reversed(nodes):
                    if n["id"] == parent_nid:
                        n["content_markdown"] += f"\n\n> **{role.title()}:** {content}"
                        n["source_blocks"].append(blk["id"])
                        break
                block_to_node[blk["id"]] = parent_nid
                continue

            # Inline sub-topic boundary (e.g., "Scribe:", "Ship Crew:", "Spy:", "Weapon Maker:")
            blk_subtopic = blk.get("subtopic")
            if not blk_subtopic and not blk.get("stitched_from"):
                blk_subtopic = extract_inline_subtopic(content)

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
            current_rule["printed_pages"].append(printed_p)
            current_rule["pdf_pages"].append(pdf_p)
            current_rule["source_blocks"].append(blk["id"])

    flush_rule()

    # 3. Build Sequential & Cross-Reference Semantic Graph Edges
    content_nodes = [n for n in nodes if n["node_type"] != "glossary_term"]
    for i in range(len(content_nodes) - 1):
        edges.append(
            {
                "source": content_nodes[i]["id"],
                "target": content_nodes[i + 1]["id"],
                "type": "NEXT_IN_BOOK",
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

    # Emit CROSS_BOOK_REF edges (e.g., PHB, p. 120 / Monster Manual) and Taxonomy Graph edges
    # (Categories, Themes, & Index Topics live cleanly in the Graph + metadata filters instead of diluting 768-d vectors!)
    page_topics_map = (book_map or {}).get("page_topics") or {}
    for n in nodes:
        for cb_target in _extract_cross_book_refs(n["content_markdown"], book_id):
            edges.append({"source": n["id"], "target": cb_target, "type": "CROSS_BOOK_REF"})
        for cat in n.get("categories") or []:
            edges.append({"source": n["id"], "target": f"category:{cat}", "type": "IN_CATEGORY"})
        for th in n.get("themes") or []:
            edges.append({"source": n["id"], "target": f"theme:{th}", "type": "HAS_THEME"})
        # Link chunk to authentic back-of-book Index topics mapped to its printed page(s)
        seen_topics: set[str] = set()
        for pg in n.get("pages") or []:
            for topic in page_topics_map.get(str(pg), []):
                slug = _slugify(topic)[:48]
                if slug and slug not in seen_topics:
                    seen_topics.add(slug)
                    edges.append({"source": n["id"], "target": f"topic:{slug}", "type": "INDEXED_UNDER"})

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

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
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

    def index_book(
        self,
        book_json: dict[str, Any],
        glossary: dict[str, str],
        book_map: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        nodes, edges = build_semantic_chunks(book_json, glossary, self.metanyms_cfg, book_map=book_map)
        book_id = book_json["book_id"]

        embed_models_used: set[str] = set()
        with self._connect() as conn:
            # Clear prior rows for this book so re-indexing is idempotent
            old_ids = [r["id"] for r in conn.execute("SELECT id FROM nodes WHERE book_id = ?", (book_id,))]
            if old_ids:
                conn.execute("DELETE FROM nodes WHERE book_id = ?", (book_id,))
                conn.execute("DELETE FROM edges WHERE source LIKE ? OR target LIKE ?", (f"{book_id}:%", f"{book_id}:%"))
                for oid in old_ids:
                    conn.execute("DELETE FROM nodes_fts WHERE id = ?", (oid,))

            for node in nodes:
                # Keep 768-d vector high-contrast: Title + Section + Intent + exact Metanyms + Content
                # (Broad Categories & Themes live cleanly in SQLite filters + Taxonomy Graph edges!)
                embed_text = (
                    f"{node['title']}\n"
                    f"Section: {' > '.join(node['breadcrumb'])}\n"
                    f"Intent: {node['intent']}\n"
                    f"Metanyms: {', '.join(node['metanyms'])}\n"
                    f"{node['content_markdown'][:2500]}"
                )
                vec, model_name = self.embedder.embed_document(embed_text)
                embed_models_used.add(model_name)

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
                        vec.astype(np.float32).tobytes(),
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

        return {
            "book_id": book_id,
            "nodes_indexed": len(nodes),
            "edges_indexed": len(edges),
            "embedding_dim": EMBED_DIM,
            "embedding_models": sorted(embed_models_used),
            "db_path": str(self.db_path),
        }

    # ------------------------------------------------------------------
    # Agent Query Interface
    # ------------------------------------------------------------------
    def search_rules(
        self,
        query: str,
        categories: Optional[list[str]] = None,
        themes: Optional[list[str]] = None,
        book_id: Optional[str] = None,
        top_k: int = 5,
        expand_graph: bool = True,
    ) -> list[dict[str, Any]]:
        """Hybrid 768-d Vector + FTS5 BM25 + Metanym Expansion + Taxonomy Filtering + 1-hop Graph Traversal."""
        expanded_terms = _extract_metanyms(query, self.metanyms_cfg)
        q_enriched = f"{query} {' '.join(expanded_terms)}".strip()
        q_vec, _ = self.embedder.embed_query(q_enriched)

        with self._connect() as conn:
            # 1. Load candidate nodes (optionally filtered by book/category/theme)
            sql = "SELECT * FROM nodes"
            params: list[Any] = []
            if book_id:
                sql += " WHERE book_id = ?"
                params.append(book_id)
            rows = conn.execute(sql, params).fetchall()

            candidates = []
            for r in rows:
                cats = json.loads(r["categories_json"])
                ths = json.loads(r["themes_json"]) if "themes_json" in r.keys() and r["themes_json"] else []
                if categories and not any(c in cats for c in categories):
                    continue
                if themes and not any(t in ths for t in themes):
                    continue
                candidates.append(r)

            if not candidates:
                return []

            # 2. Dense 768-d cosine similarity
            mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in candidates])
            sims = mat @ q_vec
            dense_ranks = {candidates[i]["id"]: rank + 1 for rank, i in enumerate(np.argsort(-sims))}
            sim_scores = {candidates[i]["id"]: float(sims[i]) for i in range(len(candidates))}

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
            row_by_id = {r["id"]: r for r in candidates}
            for nid in row_by_id:
                score = 1.0 / (rrf_k + dense_ranks.get(nid, 999))
                if nid in fts_ranks:
                    score += 1.0 / (rrf_k + fts_ranks[nid])
                scored.append((score, nid))
            scored.sort(reverse=True)

            # 5. Optional 1-hop graph neighborhood
            G = self.load_graph() if expand_graph else None

            results = []
            for score, nid in scored[:top_k]:
                r = row_by_id[nid]
                related = []
                if G is not None and nid in G:
                    for _, nbr, edata in G.out_edges(nid, data=True):
                        if edata.get("rel_type") != "NEXT_IN_BOOK":
                            related.append({"id": nbr, "relation": edata.get("rel_type")})
                results.append(
                    {
                        "id": nid,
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
                    }
                )
            return results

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
