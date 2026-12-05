"""Unit tests for v2.2 Content-Agnostic Block Normalizer, 5W+1H Factoid Graph, and Heat-Based Chunk Retriever."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.block_normalizer import normalize_decoded_block, normalize_decoded_page_blocks
from src.factoid_graph import extract_factoid_5w1h_edges
from src.heat_retriever import pack_hot_block_spans, retrieve_hot_chunks
from src.semantic_index import RulesKnowledgeBase


class _OfflineHashEmbedder:
    online = False
    model = "offline_hash_768_fallback"

    def _vec(self, text: str):
        import numpy as np
        v = np.zeros(768, dtype=np.float32)
        for tok in text.lower().split():
            h = hash(tok.strip(".,:;!?()[]")) % 768
            v[h] += 1.0
        n = float(np.linalg.norm(v))
        if n > 0:
            v /= n
        return v

    def embed_documents_batch(self, texts: list[str], batch_size: int = 32):
        return [self._vec(t) for t in texts], self.model

    def embed_query(self, text: str):
        return self._vec(text), self.model


class TestContentAgnosticBlockNormalizer(unittest.TestCase):
    def test_two_column_key_value_block_becomes_property_list(self):
        # Generic sci-fi/boardgame/RPG card metadata (proves zero D&D hardcoding!)
        blk = {
            "id": "p-10:b1",
            "role": "table",
            "content": "Class: Corvette    Range: 12 Hexes\nCost: 450 Credits    Speed: 4\nArmor: Light    Crew: 6",
        }
        changed = normalize_decoded_block(blk)
        self.assertTrue(changed)
        self.assertEqual(blk["role"], "property_list")
        self.assertIn("**Class:** Corvette", blk["content"])
        self.assertIn("**Range:** 12 Hexes", blk["content"])
        self.assertEqual(blk["structured_kv"]["Speed"], "4")
        self.assertEqual(blk["structured_kv"]["Crew"], "6")

    def test_hanging_indent_numbered_list_demoted_from_table(self):
        blk = {
            "id": "p-22:b2",
            "role": "table",
            "content": "4. Power to pass through overgrown areas without leaving any discernible trail at normal speed.",
        }
        self.assertTrue(normalize_decoded_block(blk))
        self.assertEqual(blk["role"], "list")

    def test_space_aligned_borderless_table_converted_to_gfm_pipes(self):
        blk = {
            "id": "p-36:b3",
            "role": "table",
            "content": "Supplies\nRope, 50 ft        4 sp\nLantern            7 gp\nRations, dry       1 gp",
        }
        self.assertTrue(normalize_decoded_block(blk))
        self.assertEqual(blk["role"], "table")
        self.assertIn("| Rope, 50 ft | 4 sp |", blk["content"])
        self.assertIn("| --- | --- |", blk["content"])

    def test_detached_table_header_reattached_by_column_count(self):
        blocks = [
            {"id": "p-41:b1", "role": "paragraph", "content": "### Roster\nIndex    Tier 1    Tier 2    Tier 3"},
            {"id": "p-41:b2", "role": "table", "content": "| 1 | Alpha | Beta | Gamma |\n| --- | --- | --- | --- |\n| 2 | Delta | Epsilon | Zeta |"},
        ]
        fixes = normalize_decoded_page_blocks(blocks)
        self.assertGreaterEqual(fixes, 1)
        self.assertTrue(blocks[1]["content"].startswith("| Index | Tier 1 | Tier 2 | Tier 3 |"))
        self.assertIn("| 1 | Alpha | Beta | Gamma |", blocks[1]["content"])
        self.assertNotIn("Tier 1", blocks[0]["content"])

    def test_dash_kv_chart_stacked_stanza_and_single_col_enum_list(self):
        # 1. Em-dash 2-col lookup chart with heading & sub-items -> property_list
        b_dash = {
            "id": "p-53:b24",
            "role": "table",
            "content": (
                "BIOMES\n\n"
                "Basalt Ridge    Crumble hazard\n"
                "Ice Shelf — Cracks under heavy walkers:\n"
                "  — Light — 1 in 6\n"
                "  — Heavy — 1 in 2\n"
                "Salt Flat — Zero traction"
            ),
        }
        self.assertTrue(normalize_decoded_block(b_dash))
        self.assertEqual(b_dash["role"], "property_list")
        self.assertIn("**Basalt Ridge:** Crumble hazard", b_dash["content"])
        self.assertIn("  - Light — 1 in 6", b_dash["content"])
        self.assertIn("Ice Shelf", b_dash["structured_kv"])

        # 2. Stacked 2-line stanza note -> property_list
        b_stanza = {
            "id": "p-102:b7",
            "role": "table",
            "content": "Thruster Output\n12 hexes — full burn\n\nSensor Sweep\nnormal or better",
        }
        self.assertTrue(normalize_decoded_block(b_stanza))
        self.assertEqual(b_stanza["role"], "property_list")
        self.assertEqual(b_stanza["structured_kv"]["Sensor Sweep"], "normal or better")

        # 3. Pure single-column short enumeration -> list
        b_enum = {
            "id": "p-30:b5",
            "role": "table",
            "content": "ALPHA\nBRAVO\nCHARLIE\nDELTA\nECHO",
        }
        self.assertTrue(normalize_decoded_block(b_enum))
        self.assertEqual(b_enum["role"], "list")
        self.assertIn("- ALPHA", b_enum["content"])

        # 4. Compact 2-space-aligned numeric/range borderless table with title -> GFM pipe table!
        b_range = {
            "id": "p-17:b19",
            "role": "table",
            "content": "Leader\n\n01-40  5th level, plate mail & shield\n41-75  6th level, magic spear\n76-95  6th level, +1 plate mail\n96-00  7th level, heavy warhorse",
        }
        self.assertTrue(normalize_decoded_block(b_range))
        self.assertEqual(b_range["role"], "table")
        self.assertTrue(b_range["content"].startswith("| # | Leader |"))
        self.assertIn("| 01-40 | 5th level, plate mail & shield |", b_range["content"])
        self.assertIn("| 96-00 | 7th level, heavy warhorse |", b_range["content"])

        # 5. Trailing orphan `*` hallucinated by VLM after a pipe table is stripped cleanly!
        b_star = {
            "id": "p-181:b15",
            "role": "table",
            "content": "| Roll | Monster |\n| --- | --- |\n| 01-50 | Dragon* |\n\n*",
        }
        self.assertTrue(normalize_decoded_block(b_star))
        self.assertTrue(b_star["content"].endswith("| 01-50 | Dragon* |"))

        # 6. Horizontal 2-up repeated-header table + split stacked header -> 1 clean canonical table!
        b_2up = {
            "id": "p-18:b21",
            "role": "table",
            "content": (
                "| Dice | Score | Origin | Dice | Score | Origin |\n"
                "| --- | --- | --- | --- | --- | --- |\n"
                "|  | 01-10 | alpha |  | 31-50 | delta |\n"
                "|  | 11-20 | beta |  | 51-00 | epsilon |\n"
                "|  | 21-30 | gamma |  |  |  |"
            ),
        }
        self.assertTrue(normalize_decoded_block(b_2up))
        self.assertTrue(b_2up["content"].startswith("| Dice Score | Origin |"))
        self.assertIn("| 01-10 | alpha |", b_2up["content"])
        self.assertIn("| 51-00 | epsilon |", b_2up["content"])
        # Verify padding row dropped and all 5 real rows stacked cleanly (header + sep + 5 rows = 7 lines)
        self.assertEqual(len(b_2up["content"].splitlines()), 7)

        # 7. Trailing empty column from split left header (`| Dice | Score | Class | Range |` shifted left)
        b_shift = {
            "id": "p-18:b5",
            "role": "table",
            "content": (
                "| Dice | Score | Role | Tier |\n"
                "| --- | --- | --- | --- |\n"
                "| 01-50 | scout | 1-4 |  |\n"
                "| 51-00 | medic | 2-5 |  |"
            ),
        }
        self.assertTrue(normalize_decoded_block(b_shift))
        self.assertTrue(b_shift["content"].startswith("| Dice Score | Role | Tier |"))
        self.assertIn("| 01-50 | scout | 1-4 |", b_shift["content"])

        # 8. Single-space numeric-range table (`01-50 ...`, `51-75 ...`) -> GFM pipe table!
        b_1sp = {
            "id": "p-30:b16",
            "role": "table",
            "content": "01-50 skill tier A\n51-75 skill tier B\n76-90 skill tier C\n91-00 skill tier D",
        }
        self.assertTrue(normalize_decoded_block(b_1sp))
        self.assertTrue(b_1sp["content"].startswith("| # | Result |"))
        self.assertIn("| 01-50 | skill tier A |", b_1sp["content"])
        self.assertIn("| 91-00 | skill tier D |", b_1sp["content"])

        # 9. Dot-leader Back Index / TOC block (paragraph OR misclassified table) -> nested Markdown list!
        b_idx = {
            "id": "p-231:b6",
            "role": "paragraph",
            "content": (
                "Abilities\n"
                "    Character Abilities .................................... 15; 9-13\n"
                "    Generation of .......................................... 11, 100\n"
                "Acid ....................................................... 64-65\n"
                "See also Alchemy"
            ),
        }
        self.assertTrue(normalize_decoded_block(b_idx))
        self.assertEqual(b_idx["role"], "list")
        self.assertIn("- Abilities", b_idx["content"])
        self.assertIn("  - Character Abilities — 15; 9-13", b_idx["content"])
        self.assertIn("- Acid — 64-65", b_idx["content"])
        self.assertIn("  - See also Alchemy", b_idx["content"])


class TestFactoid5W1HAndHeatRetriever(unittest.TestCase):
    def test_extract_factoid_5w1h_edges_from_properties_and_breadcrumbs(self):
        node = {
            "id": "book:rule:001",
            "node_type": "rule",
            "title": "First Level Abilities",
            "breadcrumb": ["ABILITIES (SCOUT)"],
            "content_markdown": "**Level:** 1\n**Range:** 30 ft\n**Duration:** 5 rounds\n**Cost:** 10 credits",
            "structured_data": {
                "properties": {"Level": "1", "Range": "30 ft", "Duration": "5 rounds", "Cost": "10 credits"}
            },
        }
        edges = extract_factoid_5w1h_edges(node)
        pairs = {(e["type"], e["target"]) for e in edges}
        self.assertIn(("WHO", "who:scout"), pairs)
        self.assertIn(("HOW", "how:level:1"), pairs)
        self.assertTrue(any(rt == "WHERE" and "range" in tgt for rt, tgt in pairs))
        self.assertTrue(any(rt == "WHEN" and "duration" in tgt for rt, tgt in pairs))

    def test_heat_retriever_boosts_5w1h_cools_rivals_diffuses_headers_and_omits_cold_columns(self):
        with tempfile.TemporaryDirectory() as td:
            kb = RulesKnowledgeBase(db_path=Path(td) / "heat_test.db")
            kb.embedder = _OfflineHashEmbedder()

            # Page 41 has a COLD unrelated column ("Term Definition") + HOT Scout Tier-1 Table + adjacent footnote
            # Page 64 has a RIVAL class ("Engineer") Tier-1 Table
            book_json = {
                "book_id": "manual",
                "pages": [
                    {
                        "pdf_page": 41,
                        "printed_page": 41,
                        "blocks": [
                            {"id": "p-41:b0", "role": "header", "content": "Unrelated Glossary Term", "breadcrumb": ["GENERAL"]},
                            {"id": "p-41:b1", "role": "paragraph", "content": "Completely unrelated filler about navigation buoys and weather flags.", "breadcrumb": ["GENERAL"]},
                            {"id": "p-41:b2", "role": "table", "content": "| Number | 1st Level | 2nd Level |\n| --- | --- | --- |\n| 1 | Track | Camouflage |\n| 2 | Listen | Snare |", "breadcrumb": ["ABILITY TABLES (SCOUT)"]},
                            {"id": "p-41:b3", "role": "footnote", "relates_to": "p-41:b2", "content": "Scouts select from 1st Level abilities at character level 1.", "breadcrumb": ["ABILITY TABLES (SCOUT)"]},
                        ],
                    },
                    {
                        "pdf_page": 64,
                        "printed_page": 64,
                        "blocks": [
                            {"id": "p-64:b1", "role": "table", "content": "| Number | 1st Level | 2nd Level |\n| --- | --- | --- |\n| 1 | Weld | Overclock |", "breadcrumb": ["ABILITY TABLES (ENGINEER)"]},
                        ],
                    },
                ],
            }
            kb.index_book(book_json, {})

            res = retrieve_hot_chunks(
                sub_queries=[{"role": "catalog", "query": "scout 1st level ability table", "weight": 1.0}],
                kb=kb,
                book_map_hits=[],
                book_ids=["manual"],
                who_targets=["scout"],
                who_exclusions=["engineer"],
                level_targets=[1],
                prefer_tables=True,
            )
            hot = res["hot_blocks"]
            self.assertTrue(len(hot) >= 1)
            # Top hot block MUST be Scout table, NOT Engineer rival table and NOT Unrelated Glossary Term!
            self.assertIn("Track", hot[0]["content_markdown"])
            self.assertGreater(res["graph_5w1h_stats"]["who_boosted"], 0)

            packed_md, included = pack_hot_block_spans(hot, max_chars=4000, min_heat_ratio=0.45)
            self.assertIn("Track", packed_md)
            self.assertNotIn("navigation buoys", packed_md)  # Cold Column 1 omitted!
            self.assertNotIn("Overclock", packed_md)         # Rival class cooled out!

            # Verify multi-turn thermal carryover keeps active node warm on vague follow-up
            res2 = retrieve_hot_chunks(
                sub_queries=[{"role": "followup", "query": "tell me more", "weight": 0.5}],
                kb=kb,
                book_map_hits=[],
                book_ids=["manual"],
                prior_heat=res["next_heat"],
            )
            self.assertTrue(any("thermal_carry" in (b.get("signals") or []) for b in res2["hot_blocks"]))

    def test_entity_heading_property_list_and_explanation_stay_unified_and_exact_phrase_wins(self):
        with tempfile.TemporaryDirectory() as td:
            kb = RulesKnowledgeBase(db_path=Path(td) / "entity_test.db")
            kb.embedder = _OfflineHashEmbedder()
            book_json = {
                "book_id": "ph",
                "pages": [
                    {
                        "pdf_page": 68,
                        "printed_page": 67,
                        "blocks": [
                            {"id": "p-68:b1", "role": "header", "content": "Magic Missile (Evocation)", "breadcrumb": ["MAGIC-USER SPELLS"]},
                            {"id": "p-68:b2", "role": "property_list", "content": "**Level:** 1\n**Range:** 6'' + 1''/level\n**Casting Time:** 1 segment", "structured_kv": {"Level": "1", "Range": "6'' + 1''/level"}, "breadcrumb": ["MAGIC-USER SPELLS"]},
                            {"id": "p-68:b3", "role": "paragraph", "content": "Explanation/Description: Use of the *magic missile* spell creates one or more magical missiles which dart forth and deal 1d4+1 damage each.", "breadcrumb": ["MAGIC-USER SPELLS"]},
                        ],
                    },
                    {
                        "pdf_page": 63,
                        "printed_page": 63,
                        "blocks": [
                            {"id": "p-63:b1", "role": "header", "content": "MISSILE DISCHARGE", "breadcrumb": ["COMBAT"]},
                            {"id": "p-63:b2", "role": "paragraph", "content": "Missile weapons like bows and slings fire missiles in combat.", "breadcrumb": ["COMBAT"]},
                        ],
                    },
                ],
            }
            kb.index_book(book_json, {})
            leaves = kb.get_leaf_nodes("ph")
            # Magic Missile header + property_list + Explanation/Description MUST be ONE unified node!
            mm_nodes = [n for n in leaves if "magic missile" in n["title"].lower()]
            self.assertEqual(len(mm_nodes), 1)

            pyr = kb.hierarchical_drill_down("tell me about magic missile", book_ids=["ph"])
            self.assertEqual(pyr["blocks"][0]["title"], "Magic Missile (Evocation)")
            self.assertIn("1d4+1", pyr["blocks"][0]["content_markdown"])


if __name__ == "__main__":
    unittest.main()
