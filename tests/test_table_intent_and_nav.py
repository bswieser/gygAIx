"""Unit tests for deterministic Table Intent (`src/table_intent.py`), List-of-Tables pre-reader, and TOC/Index fast-path."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.prereader import parse_list_of_tables_text
from src.rules_chat import lookup_book_map_fast_path
from src.semantic_index import build_semantic_chunks
from src.table_intent import classify_table_intent


class TestTableIntentClassifier(unittest.TestCase):
    def test_random_generator_percentile_d100(self):
        md = (
            "| Dice Score | Monster Encounter | Number Appearing |\n"
            "| --- | --- | --- |\n"
            "| 01-25 | Orcs | 2-8 |\n"
            "| 26-60 | Goblins | 3-12 |\n"
            "| 61-95 | Skeletons | 1-6 |\n"
            "| 96-00 | Ogre | 1 |\n"
        )
        ti = classify_table_intent("Wandering Monster Level I", md, breadcrumb=["DUNGEON", "Encounters"])
        self.assertEqual(ti["table_kind"], "random_generator")
        self.assertEqual(ti["roll_spec"], "1d100 (d%)")
        self.assertEqual(ti["roll_column"], "Dice Score")
        self.assertIn("1d100 (d%)", ti["when_to_use"])
        self.assertIn("Monster Encounter", ti["outputs"])

    def test_random_generator_1d20_and_2d6(self):
        md_20 = (
            "| Roll | Room Contents |\n"
            "| --- | --- |\n"
            "| 1-12 | Empty |\n"
            "| 13-14 | Monster only |\n"
            "| 15-17 | Monster & Treasure |\n"
            "| 18-19 | Special / Trick |\n"
            "| 20 | Treasure |\n"
        )
        ti20 = classify_table_intent("Random Dungeon Room Contents", md_20)
        self.assertEqual(ti20["table_kind"], "random_generator")
        self.assertEqual(ti20["roll_spec"], "1d20")

        md_2d6 = (
            "| Die Score | Monster Reaction |\n"
            "| --- | --- |\n"
            "| 2 | Immediate attack |\n"
            "| 3-5 | Hostile |\n"
            "| 6-8 | Uncertain |\n"
            "| 9-11 | Friendly |\n"
            "| 12 | Enthusiastic |\n"
        )
        ti2d6 = classify_table_intent("Monster Reaction Table", md_2d6)
        self.assertEqual(ti2d6["table_kind"], "random_generator")
        self.assertEqual(ti2d6["roll_spec"], "2d6")

    def test_progression_table_is_not_misclassified_as_generator(self):
        md = (
            "| Cleric Level | Experience Points | 1st | 2nd | 3rd | 4th |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| 1 | 0 | 1 | - | - | - |\n"
            "| 2 | 1,500 | 2 | - | - | - |\n"
            "| 3 | 3,000 | 2 | 1 | - | - |\n"
            "| 7 | 55,000 | 3 | 3 | 2 | 1 |\n"
        )
        ti = classify_table_intent("Cleric Spells Usable by Class and Level", md)
        self.assertEqual(ti["table_kind"], "progression_table")
        self.assertIsNone(ti["roll_spec"])
        self.assertIn("Progression table", ti["when_to_use"])

    def test_matrix_lookup_and_catalog_reference(self):
        md_mat = (
            "| Question Is | General | Specific | Exacting | G.P. Costs |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| Out Of Fields | 1-6 r. | 2-24 d. | - | 100/d. |\n"
            "| Major Field | 1-4 r. | 2-20 d. | 5-40 d. | 500/d. |\n"
        )
        ti_m = classify_table_intent("Information Discovery Time And Cost Table", md_mat, breadcrumb=["HIRELINGS", "Sages"])
        self.assertEqual(ti_m["table_kind"], "matrix_lookup")
        self.assertIsNone(ti_m["roll_spec"])

        md_cat = (
            "| Weapon | Cost | Weight | Damage S-M |\n"
            "| --- | --- | --- | --- |\n"
            "| Dagger | 2 gp | 10 | 1-4 |\n"
            "| Longsword | 15 gp | 60 | 1-8 |\n"
        )
        ti_c = classify_table_intent("Weapons", md_cat)
        self.assertEqual(ti_c["table_kind"], "catalog_reference")

    def test_semantic_index_stamps_rich_table_intent_on_table_nodes(self):
        book_json = {
            "book_id": "dmg",
            "pages": [
                {
                    "pdf_page": 175,
                    "printed_page": 174,
                    "blocks": [
                        {
                            "id": "p-175:tbl_1",
                            "role": "table",
                            "breadcrumb": ["APPENDIX A", "Wandering Monsters"],
                            "content": "| Dice | Encounter |\n| --- | --- |\n| 1-10 | Giant Rats |\n| 11-20 | Kobolds |",
                            "structured_table": {"title": "Level I Wandering Monster Table"},
                        }
                    ],
                }
            ],
        }
        nodes, _ = build_semantic_chunks(book_json, {})
        tbl_node = next(n for n in nodes if n["node_type"] == "table")
        ti = tbl_node["structured_data"]["table_intent"]
        self.assertEqual(ti["table_kind"], "random_generator")
        self.assertEqual(ti["roll_spec"], "1d20")
        self.assertIn("1d20", tbl_node["intent"])


class TestListOfTablesAndBookMapFastPath(unittest.TestCase):
    def test_parse_list_of_tables_and_toc_index_harvest(self):
        bm = {"page_offset": -1, "page_anchors": [{"pdf_page": 34, "printed_page": 33, "offset": -1}], "total_pages": 240}
        raw_pages = [
            {
                "pdf_page": 7,
                "text": (
                    "LIST OF TABLES\n"
                    "Attack Matrix for Clerics ...... 74\n"
                    "Saving Throw Matrix (p. 79)\n"
                ),
            }
        ]
        chapters = [
            {"title": "HIRELINGS", "printed_start": 28, "subsections": [{"title": "Information Discovery Time And Cost Table", "printed_page": 33}]}
        ]
        page_topics = {"67": ["Morale Check Table", "Combat"]}
        tbl_dir = parse_list_of_tables_text(raw_pages, bm, chapters=chapters, page_topics=page_topics)
        titles = {e["title"]: e for e in tbl_dir}
        self.assertIn("Attack Matrix for Clerics", titles)
        self.assertEqual(titles["Attack Matrix for Clerics"]["printed_page"], 74)
        self.assertEqual(titles["Attack Matrix for Clerics"]["pdf_page"], 75)
        self.assertEqual(titles["Attack Matrix for Clerics"]["source"], "list_of_tables")
        self.assertIn("Information Discovery Time And Cost Table", titles)
        self.assertEqual(titles["Information Discovery Time And Cost Table"]["source"], "toc")
        self.assertIn("Morale Check Table", titles)
        self.assertEqual(titles["Morale Check Table"]["source"], "index")

    def test_lookup_book_map_fast_path_hits_table_list_toc_and_back_index(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            bdir = ws / "dmg"
            (bdir / "package" / "data").mkdir(parents=True, exist_ok=True)
            (bdir / "book_map.json").write_text(
                json.dumps({
                    "book_id": "dmg",
                    "total_pages": 240,
                    "page_offset": -1,
                    "page_anchors": [{"pdf_page": 34, "printed_page": 33, "offset": -1}],
                    "chapters": [
                        {
                            "title": "HIRELINGS",
                            "printed_start": 28,
                            "printed_end": 35,
                            "pdf_start": 29,
                            "pdf_end": 36,
                            "subsections": [{"title": "Sages", "printed_page": 31}],
                        }
                    ],
                    "table_directory": [
                        {"title": "Attack Matrix for Clerics", "printed_page": 74, "pdf_page": 75, "source": "list_of_tables"}
                    ],
                    "page_topics": {
                        "33": ["Sage information discovery cost", "Sages"],
                        "67": ["Morale checks"],
                    },
                }),
                encoding="utf-8",
            )
            (bdir / "package" / "data" / "tables_executable.json").write_text(
                json.dumps([
                    {
                        "title": "Wandering Monster Level I",
                        "printed_pages": [174],
                        "table_kind": "random_generator",
                        "roll_dice": "1d20",
                        "when_to_use": "Roll 1d20 to generate a wandering monster on Dungeon Level I.",
                    }
                ]),
                encoding="utf-8",
            )

            h_tbl = lookup_book_map_fast_path("Show me the Attack Matrix for Clerics table", ws, book_ids=["dmg"])
            self.assertTrue(any(h["source"] == "table_list" and 75 in h["pdf_pages"] for h in h_tbl))

            h_idx = lookup_book_map_fast_path("sage information discovery cost", ws, book_ids=["dmg"])
            self.assertTrue(any(h["source"] == "back_index" and 34 in h["pdf_pages"] for h in h_idx))

            h_exec = lookup_book_map_fast_path("roll wandering monster level I", ws, book_ids=["dmg"])
            self.assertTrue(any(h["source"] == "executable_table" and h.get("roll_dice") == "1d20" for h in h_exec))


if __name__ == "__main__":
    unittest.main()
