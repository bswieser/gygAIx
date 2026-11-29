"""
Unit & regression tests for `src.prereader` parsers and `src.semantic_index`:
  - TOC hierarchical parsing + printed->PDF anchor mapping
  - Glossary parsing + inline aliases + cross-book refs
  - Semicolon-aware combined DMG/PHB Index parsing (`see` metanyms + `See also` edges + primary book pages)
  - Metanym short-token word-boundary matching (`"ac"` must NOT match `"character"`)
  - Sub-topic chunk boundaries + clean 768-d vector vs. Taxonomy Graph (`IN_CATEGORY`, `HAS_THEME`, `INDEXED_UNDER`, `CROSS_BOOK_REF`)
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.prereader import parse_glossary_text, parse_index_text, parse_toc_text
from src.semantic_index import (
    Embedder768,
    RulesKnowledgeBase,
    _extract_metanyms,
    build_semantic_chunks,
    load_metanyms_config,
)


class TestPreReaderAndSemanticIndex(unittest.TestCase):
    def test_parse_toc_glossary_and_semicolon_index(self):
        bmap = {"total_pages": 240, "page_offset": -1, "page_anchors": [{"pdf_page": 4, "printed_page": 3}]}
        toc_raw = [
            {
                "pdf_page": 4,
                "text": "\n".join(
                    [
                        "HIRELINGS ........................ 28",
                        "  — STANDARD HIRELINGS ........... 28",
                        "  — EXPERT HIRELINGS ............. 29",
                        "HENCHMEN ......................... 34",
                        "  — LOYALTY OF HENCHMEN .......... 36",
                    ]
                ),
            }
        ]
        chapters, toc_by_page = parse_toc_text(toc_raw, bmap)
        self.assertEqual(len(chapters), 2)
        self.assertEqual(chapters[0]["title"], "HIRELINGS")
        self.assertEqual((chapters[0]["printed_start"], chapters[0]["printed_end"]), (28, 33))
        self.assertEqual((chapters[0]["pdf_start"], chapters[0]["pdf_end"]), (29, 34))
        self.assertEqual(len(chapters[0]["subsections"]), 2)

        gloss_raw = [
            {
                "pdf_page": 228,
                "text": "Gold Piece — Standard coin (Also gp) used across campaigns (see PHB, p. 35).\n"
                "Wandering Monster — Any encounter not previously keyed by the DM.",
            }
        ]
        gloss, seed_mets, cb_refs = parse_glossary_text(gloss_raw)
        self.assertIn("Gold Piece", gloss)
        self.assertIn("gp", seed_mets.get("Gold Piece", []))
        self.assertEqual(cb_refs[0]["target_page"], 35)

        idx_raw = [
            {
                "pdf_page": 231,
                "text": "\n".join(
                    [
                        "Combat ........................ 61-63; 104-105",
                        "Fortress see Castle",
                        "Henchmen ...................... 34-36; 39",
                        "  See also Hirelings",
                    ]
                ),
            }
        ]
        page_topics, idx_mets, see_also = parse_index_text(idx_raw)
        # Semicolon-aware: DMG pages 61-63 included; PHB pages 104-105 NOT polluted into DMG page_topics!
        self.assertIn("Combat", page_topics.get("61", []))
        self.assertNotIn("104", page_topics)
        self.assertIn("Fortress", idx_mets.get("Castle", []))
        self.assertEqual(see_also[0], {"source": "Henchmen", "target": "Hirelings"})

    def test_short_metanym_word_boundary_no_false_substring_match(self):
        """Regression: short alias 'ac' must NOT false-match inside 'character' or 'attack'."""
        cfg = load_metanyms_config()
        mets = _extract_metanyms("Each character can carry a backpack.", cfg)
        self.assertNotIn("armor_class", mets)
        mets_ac = _extract_metanyms("The fighter has AC 4 in chainmail.", cfg)
        self.assertIn("armor_class", mets_ac)

    def test_subtopic_chunks_and_taxonomy_graph_edges(self):
        book_json = {
            "book_id": "testbook",
            "pages": [
                {
                    "pdf_page": 35,
                    "printed_page": 34,
                    "running_headers": ["HIRELINGS"],
                    "blocks": [
                        {
                            "id": "p-35:block_1",
                            "role": "paragraph",
                            "subtopic": "Scribe",
                            "breadcrumb": ["HIRELINGS", "Scribe"],
                            "content": "**Scribe:** Copies scrolls for 10 g.p. per day (see PHB, p. 120).",
                        },
                        {
                            "id": "p-35:block_2",
                            "role": "paragraph",
                            "subtopic": "Spy",
                            "breadcrumb": ["HIRELINGS", "Spy"],
                            "content": "**Spy:** Gathers intelligence on rival strongholds for gold.",
                        },
                        {
                            "id": "p-35:block_3",
                            "role": "map",
                            "breadcrumb": ["SAMPLE DUNGEON"],
                            "content": "![Dungeon](assets/p-96_b1.webp)\n\n```dot\ngraph MapFSM { \"1\" -- \"2\"; }\n```",
                            "structured_visual": {"visual_type": "map", "title": "Sample Dungeon", "map_encoding": "fsm"},
                        },
                    ],
                }
            ],
            "cross_references": [],
        }
        bmap = {
            "page_topics": {"34": ["Expert Hirelings", "Spying"]},
            "index_metanyms": {"Castle": ["Stronghold"]},
        }
        nodes, edges = build_semantic_chunks(book_json, {"g.p.": "Gold Pieces"}, book_map=bmap)
        titles = [n["title"] for n in nodes]
        self.assertIn("Scribe", titles)
        self.assertIn("Spy", titles)
        self.assertIn("Sample Dungeon", titles)

        rel_types = {e["type"] for e in edges}
        self.assertTrue({"IN_CATEGORY", "HAS_THEME", "INDEXED_UNDER", "CROSS_BOOK_REF"}.issubset(rel_types))

        # Test offline dry-run SQLite + FTS5 + 768-d indexing & theme hard-filtering
        with tempfile.TemporaryDirectory() as td:
            kb = RulesKnowledgeBase(Path(td) / "test.db", embedder=Embedder768(dry_run=True))
            stats = kb.index_book(book_json, {"g.p.": "Gold Pieces"}, book_map=bmap)
            self.assertEqual(stats["embedding_dim"], 768)
            hits = kb.search_rules("how much does a spy cost", themes=["npc_social_loyalty"], top_k=3)
            self.assertGreaterEqual(len(hits), 1)
            self.assertTrue(all("npc_social_loyalty" in h["themes"] for h in hits))


if __name__ == "__main__":
    unittest.main()
