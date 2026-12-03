import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from src.layout_engine import HybridLayoutEngine
from src.rationalizer import apply_rationalization_fixes, rationalize_page
from src.table_strategies import (
    ColumnHoleTableStrategy,
    FlowCrossingOrderStrategy,
    GreyBandTableStrategy,
    LayoutContext,
    SmallBlockMatrixStrategy,
    ZoneColumnStrategy,
)


class TestTableStrategiesAndRationalizer(unittest.TestCase):
    def test_grey_band_strategy_detects_light_grey_alternating_table_on_raw_grayscale(self):
        # 800x600 synthetic white page (248) with 3 light-grey alternating table bands (205) + dark text (40)
        gray = np.full((600, 800), 248, dtype=np.uint8)
        ink = np.zeros((600, 800), dtype=np.uint8)
        # Header line above shaded rows
        ink[182:192, 60:720] = 1
        gray[182:192, 60:720] = 40
        # 3 alternating grey bands at y=200..220, 240..260, 280..300
        for y0 in (200, 240, 280):
            gray[y0 : y0 + 20, 40:760] = 205
            # Dark text characters inside the grey band
            for cx in range(60, 740, 45):
                gray[y0 + 4 : y0 + 15, cx : cx + 18] = 35
                ink[y0 + 4 : y0 + 15, cx : cx + 18] = 1
        # Final unshaded row below
        ink[306:316, 60:720] = 1
        gray[306:316, 60:720] = 40

        boxes = GreyBandTableStrategy().detect(ink, gray)
        self.assertEqual(len(boxes), 1)
        x1, y1, x2, y2 = boxes[0]
        self.assertLessEqual(y1, 185)   # Absorbed header line above!
        self.assertGreaterEqual(y2, 314)  # Absorbed unshaded final row below!
        self.assertGreater(x2 - x1, 600)

    def test_small_block_matrix_reconstitutes_full_width_shattered_table(self):
        mask = np.zeros((800, 750), dtype=np.uint8)
        leaves = []
        # 8 narrow columns across full page width at y=500..620 (simulating DMG p-174 shattered matrix)
        for col in range(8):
            x1 = 30 + col * 86
            x2 = x1 + 42
            leaves.append({"type": "leaf", "role": "paragraph", "bbox": [x1, 510, x2, 620], "density": 0.15, "meta": {}})
        # Plus 1 unrelated normal prose paragraph above
        leaves.insert(0, {"type": "leaf", "role": "paragraph", "bbox": [25, 100, 360, 250], "density": 0.2, "meta": {}})

        ctx = LayoutContext(body_mask=mask, body_gray=None, page_w=750, page_h=800)
        out = SmallBlockMatrixStrategy().transform(leaves, ctx)
        tables = [lf for lf in out if lf["role"] == "table"]
        self.assertEqual(len(tables), 1)
        self.assertGreater(tables[0]["bbox"][2] - tables[0]["bbox"][0], 600)
        # Normal prose paragraph untouched
        self.assertEqual(len(out), 2)

    def test_column_hole_strategy_classifies_borderless_table_and_ignores_prose(self):
        mask = np.zeros((400, 400), dtype=np.uint8)
        # Borderless `Die | Result` table in [20, 20, 360, 220]: left col x=25..65, clean 45px hole x=66..110, right col x=111..340
        # Spanning title on row 0
        mask[25:35, 25:290] = 1
        for r in range(8):
            y0 = 48 + r * 20
            mask[y0 : y0 + 10, 25:62] = 1
            mask[y0 : y0 + 10, 112:335] = 1

        # Normal prose in [20, 240, 360, 380]: short uniform 5px word spaces, no aligned vertical hole
        for r in range(6):
            y0 = 248 + r * 20
            for wx in range(25, 340, 38):
                mask[y0 : y0 + 10, wx : wx + 32] = 1

        strat = ColumnHoleTableStrategy()
        tbl_info = strat.detect_table_score(mask, [20, 20, 360, 220], 800)
        prose_info = strat.detect_table_score(mask, [20, 240, 360, 380], 800)
        self.assertTrue(tbl_info["is_table"])
        self.assertFalse(prose_info["is_table"])

    def test_flow_crossing_detector_and_vision_rationalizer_catch_scrambled_order_and_monster_box(self):
        # Scrambled layout: Col 1 table BEFORE its own header + Col 2 interleaved + monster paragraph box
        layout = {
            "page_metadata": {"page_id": "p-172", "source_width": 750, "source_height": 1000},
            "blocks": [
                {"id": "b1", "role": "table", "reading_order": 1, "bbox": [30, 120, 360, 240]},
                {"id": "b2", "role": "header", "reading_order": 2, "bbox": [30, 80, 280, 105]},   # Backward jump!
                {"id": "b3", "role": "paragraph", "reading_order": 3, "bbox": [400, 100, 720, 220]},
                {"id": "b4", "role": "paragraph", "reading_order": 4, "bbox": [30, 260, 360, 340]},  # Zigzag back to L!
                {"id": "b5", "role": "paragraph", "reading_order": 5, "bbox": [10, 380, 730, 950]},  # Monster box!
            ],
        }
        flow = FlowCrossingOrderStrategy.audit_reading_order(layout["blocks"], 750, 1000)
        self.assertFalse(flow["is_clean"])
        self.assertGreater(flow["energy"], 0)
        self.assertEqual(flow["suggested_order"], ["b2", "b1", "b4", "b3", "b5"])

        # Even if a naive LLM returns makes_sense=True, Vision+Deterministic Rationalizer MUST override it!
        fake_client = MagicMock()
        fake_client.chat.return_value = json.dumps(
            {"makes_sense": True, "confidence": 1.0, "verdict": "Looks fine", "issues": [], "proposed_fixes": []}
        )
        img = Image.new("RGB", (750, 1000), (250, 250, 250))
        res = rationalize_page(layout, {"blocks": []}, img, fake_client)
        self.assertFalse(res["makes_sense"])
        self.assertTrue(res["vision_overlay_used"])
        # Verify vision image was actually passed to gemma4!
        self.assertIsNotNone(fake_client.chat.call_args.kwargs.get("images_b64"))
        ops = [f["op"] for f in res["proposed_fixes"]]
        self.assertIn("reorder_all", ops)
        self.assertIn("split", ops)

        # Verify reorder_all applies cleanly
        upd, _, log = apply_rationalization_fixes(
            layout, [f for f in res["proposed_fixes"] if f["op"] == "reorder_all"], work_img=img
        )
        ordered = [b["id"] for b in sorted(upd, key=lambda x: x["reading_order"])]
        self.assertEqual(ordered, ["b2", "b1", "b4", "b3", "b5"])

    def test_real_dmg_p172_p173_p174_layouts_when_local_scans_present(self):
        """Local visual/structural regression on DMG p-172, p-173, p-174 (skips cleanly on CI)."""
        eng = HybridLayoutEngine()
        p172 = Path(r"D:\D-and-D\dmg\p-172\original\dmg-172.png")
        p173 = Path(r"D:\D-and-D\dmg\p-173\original\dmg-173.png")
        p174 = Path(r"D:\D-and-D\dmg\p-174\original\dmg-174.png")
        if not (p172.exists() and p173.exists() and p174.exists()):
            self.skipTest("Local DMG p-172..174 scans not present (BYOB)")

        # p-172: clean flow order (zero backward jumps, zero zigzags) + bottom illustration isolated!
        l172 = eng.analyze_page(p172, page_id="p-172")
        pm172 = l172["page_metadata"]
        f172 = FlowCrossingOrderStrategy.audit_reading_order(l172["blocks"], pm172["source_width"], pm172["source_height"])
        self.assertEqual(len(f172["backward_col_jumps"]), 0)
        self.assertEqual(f172["column_zigzags"], 0)
        self.assertTrue(any(b["role"] == "illustration" for b in l172["blocks"]))

        # p-173: NO monster paragraph box swallowing bottom 70%; bottom art isolated; tables classified as table!
        l173 = eng.analyze_page(p173, page_id="p-173")
        pm173 = l173["page_metadata"]
        sw173, sh173 = pm173["source_width"], pm173["source_height"]
        monster_173 = [
            b for b in l173["blocks"]
            if b["role"] == "paragraph"
            and (b["bbox"][2] - b["bbox"][0]) > sw173 * 0.72
            and (b["bbox"][3] - b["bbox"][1]) > sh173 * 0.30
        ]
        self.assertEqual(monster_173, [])
        self.assertTrue(any(b["role"] == "illustration" for b in l173["blocks"]))
        self.assertGreaterEqual(sum(1 for b in l173["blocks"] if b["role"] == "table"), 4)

        # p-174: middle shaded Wilderness Matrix is 1 intact table; ZERO zipper zigzags; bottom art isolated!
        l174 = eng.analyze_page(p174, page_id="p-174")
        pm174 = l174["page_metadata"]
        sw174, sh174 = pm174["source_width"], pm174["source_height"]
        f174 = FlowCrossingOrderStrategy.audit_reading_order(l174["blocks"], sw174, sh174)
        self.assertEqual(f174["column_zigzags"], 0)
        wide_tables = [
            b for b in l174["blocks"]
            if b["role"] == "table" and (b["bbox"][2] - b["bbox"][0]) > sw174 * 0.75
        ]
        self.assertGreaterEqual(len(wide_tables), 1)
        self.assertTrue(any(b["role"] == "illustration" for b in l174["blocks"]))

        # p-75 (Combat Matrices): 4 unified tables (ZERO split halves!), 4 linked Table Title headers, >= 4 linked notes!
        p75_lay_path = Path("D:/D-and-D/workspace/dmg/layouts/layout_p-75.json")
        if p75_lay_path.exists():
            src75 = Path(json.loads(p75_lay_path.read_text(encoding="utf-8")).get("page_metadata", {}).get("source_path") or "")
            if src75.exists():
                l75 = eng.analyze_page(src75, page_id="p-75")
                b75 = l75["blocks"]
                t75 = [b for b in b75 if b["role"] == "table"]
                self.assertEqual(len(t75), 4)
                t75_ids = {t["id"] for t in t75}
                hdrs_75 = [b for b in b75 if b["role"] == "header" and b.get("relates_to") in t75_ids]
                notes_75 = [b for b in b75 if b["role"] == "note_or_legend" and b.get("relates_to") in t75_ids]
                self.assertEqual(len(hdrs_75), 4)
                self.assertGreaterEqual(
                    len(notes_75) + sum(1 for b in b75 if b["role"] == "list" and b.get("relates_to") in t75_ids),
                    4,
                )

        # p-76 (Assassins / Monsters / Magic Weapons / Undead): ZERO false illustrations, 4 unified tables!
        p76_lay_path = Path("D:/D-and-D/workspace/dmg/layouts/layout_p-76.json")
        if p76_lay_path.exists():
            src76 = Path(json.loads(p76_lay_path.read_text(encoding="utf-8")).get("page_metadata", {}).get("source_path") or "")
            if src76.exists():
                l76 = eng.analyze_page(src76, page_id="p-76")
                b76 = l76["blocks"]
                self.assertEqual([b for b in b76 if b["role"] == "illustration"], [])
                self.assertEqual(len([b for b in b76 if b["role"] == "table"]), 4)

        # p-77 (Psionic vs. Psionic): ZERO false illustrations, 1 intact full-width Psionic table, 1 list!
        p77_lay_path = Path("D:/D-and-D/workspace/dmg/layouts/layout_p-77.json")
        if p77_lay_path.exists():
            src77 = Path(json.loads(p77_lay_path.read_text(encoding="utf-8")).get("page_metadata", {}).get("source_path") or "")
            if src77.exists():
                l77 = eng.analyze_page(src77, page_id="p-77")
                b77 = l77["blocks"]
                pm77 = l77["page_metadata"]
                sw77, sh77 = pm77["source_width"], pm77["source_height"]
                self.assertEqual([b for b in b77 if b["role"] == "illustration"], [])
                full_psionic = [
                    b for b in b77
                    if b["role"] == "table"
                    and (b["bbox"][2] - b["bbox"][0]) > sw77 * 0.80
                    and (b["bbox"][3] - b["bbox"][1]) > sh77 * 0.35
                ]
                self.assertEqual(len(full_psionic), 1)
                self.assertGreaterEqual(len([b for b in b77 if b["role"] == "list"]), 1)

    def test_rowspan_flattening_repeats_group_cell_on_every_row(self):
        from src.book_cursor import DivideAndConquerDecoder

        # Case 1: HTML <td rowspan="3">01 to 25</td> repeats value cleanly on all 3 rows
        html_rs = (
            "<table>"
            "<tr><th>Psionic Strength</th><th>Attack Mode</th><th>Mind Blank</th></tr>"
            "<tr><td rowspan='3'>01 to 25</td><td>Psionic Blast</td><td>3</td></tr>"
            "<tr><td>Mind Thrust</td><td>12</td></tr>"
            "<tr><td>Ego Whip</td><td>8</td></tr>"
            "</table>"
        )
        md1, st1 = DivideAndConquerDecoder._merge_markdown_table_slices([html_rs])
        self.assertEqual([r[0] for r in st1["rows"]], ["01 to 25", "01 to 25", "01 to 25"])
        self.assertNotIn("<td", md1.lower())

        # Case 2: Markdown table with >=2 grouped col-0 blank-filled rowspans forward-fills cleanly!
        md_rs = (
            "| Strength | Attack Mode | Mind Blank |\n"
            "| --- | --- | --- |\n"
            "| 01 to 25 | Psionic Blast | 3 |\n"
            "| | Mind Thrust | 12 |\n"
            "| 26 to 50 | Psionic Blast | 6 |\n"
            "| | Mind Thrust | 15 |"
        )
        md2, st2 = DivideAndConquerDecoder._merge_markdown_table_slices([md_rs])
        self.assertEqual([r[0] for r in st2["rows"]], ["01 to 25", "01 to 25", "26 to 50", "26 to 50"])
        self.assertIn("| 26 to 50 | Mind Thrust | 15 |", md2)

    def test_pre_ocr_rationalize_and_apply_on_undecoded_page(self):
        import tempfile
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        import server

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            bdir = ws / "preocr_book"
            (bdir / "layouts").mkdir(parents=True)
            (bdir / "pages_decoded").mkdir(parents=True)
            img_path = bdir / "p-1.jpg"
            Image.new("RGB", (600, 900), (255, 255, 255)).save(img_path)

            lay = {
                "page_metadata": {
                    "page_id": "p-1",
                    "source_path": str(img_path),
                    "source_width": 600,
                    "source_height": 900,
                    "work_width": 600,
                    "work_height": 900,
                    "highres_width": 1200,
                    "highres_height": 1800,
                },
                "blocks": [
                    {"id": "block_1", "role": "illustration", "reading_order": 1, "bbox": [40, 100, 560, 420]},
                ],
            }
            (bdir / "layouts" / "layout_p-1.json").write_text(json.dumps(lay), encoding="utf-8")

            class _StubCli:
                def __init__(self, *args, **kwargs):
                    pass
                def is_reachable(self):
                    return True
                def resolve_model(self, m, fallbacks):
                    return m
                def chat(self, *args, **kwargs):
                    return json.dumps({
                        "makes_sense": False,
                        "confidence": 0.91,
                        "verdict": "block_1 is a shaded table wrongly tagged illustration.",
                        "issues": ["block_1 should be table"],
                        "proposed_fixes": [
                            {"op": "retag", "block_id": "block_1", "new_role": "table", "reason": "Shaded table"},
                            {"op": "reocr", "block_id": "block_1", "reason": "Should be stripped in pre-OCR mode"},
                        ],
                    })

            with patch.object(server, "WORKSPACE_DIR", ws), patch.object(server, "OllamaClient", _StubCli):
                client = TestClient(server.app)
                # Pre-OCR rationalize works with NO decoded_p-1.json!
                r_rat = client.post("/api/books/preocr_book/page/1/rationalize", json={"auto_flag": True})
                self.assertEqual(r_rat.status_code, 200)
                data = r_rat.json()
                self.assertIsNone(data["decoded"])
                # Verify `reocr` op was stripped in pre-OCR mode, leaving only the layout `retag` fix!
                fixes = data["rationalization"]["proposed_fixes"]
                self.assertEqual(len(fixes), 1)
                self.assertEqual(fixes[0]["op"], "retag")
                self.assertEqual(data["review"]["status"], "flagged")

                # Applying pre-OCR layout fix updates layout_p-1.json cleanly without needing decoded JSON!
                r_app = client.post("/api/books/preocr_book/page/1/rationalize/apply", json={"fix_indices": [0]})
                self.assertEqual(r_app.status_code, 200)
                updated_lay = json.loads((bdir / "layouts" / "layout_p-1.json").read_text(encoding="utf-8"))
                self.assertEqual(updated_lay["blocks"][0]["role"], "table")
                self.assertNotIn("visual_audit", updated_lay)

    def test_list_block_strategy_and_3_level_list_markdown_normalizer(self):
        from src.book_cursor import DivideAndConquerDecoder
        from src.table_strategies import LayoutContext, ListBlockStrategy

        w, h = 800, 1000
        body_mask = np.zeros((h, w), dtype=np.uint8)
        for y in (889, 914, 938, 962, 986):
            body_mask[y : y + 10, 388:690] = 1
        ctx = LayoutContext(body_mask=body_mask, body_gray=None, page_w=w, page_h=h)
        leaves = [
            {"type": "leaf", "role": "table", "bbox": [391, 588, 764, 877], "density": 0.25},
            {"type": "leaf", "role": "paragraph", "bbox": [388, 889, 600, 900], "density": 0.15},
            {"type": "leaf", "role": "paragraph", "bbox": [388, 914, 693, 924], "density": 0.15},
            {"type": "leaf", "role": "paragraph", "bbox": [388, 938, 685, 948], "density": 0.15},
            {"type": "leaf", "role": "paragraph", "bbox": [388, 962, 709, 972], "density": 0.15},
            {"type": "leaf", "role": "paragraph", "bbox": [388, 986, 705, 997], "density": 0.15},
        ]
        out = ListBlockStrategy().transform(leaves, ctx)
        self.assertEqual(len(out), 2)
        lst = next(x for x in out if x["role"] == "list")
        self.assertEqual(lst["meta"]["list_items_merged"], 5)
        self.assertEqual(lst["bbox"], [388, 889, 709, 997])

        # Verify 1-3 level nested bulleted, ordered, and superscript-footnote list normalization
        raw_list = (
            "• Combat Sequence\n"
            "  1) Determine Surprise\n"
            "    a. Roll 1d6 per side\n"
            "  2. Roll Initiative\n"
            "¹ Thieves double damage.\n"
            "² Thieves triple damage."
        )
        norm = DivideAndConquerDecoder.normalize_list_markdown(raw_list)
        self.assertEqual(
            norm,
            "- Combat Sequence\n"
            "  1. Determine Surprise\n"
            "    a. Roll 1d6 per side\n"
            "  2. Roll Initiative\n"
            "1. Thieves double damage.\n"
            "2. Thieves triple damage.",
        )

    def test_zero_html_guarantee_and_qa_html_and_art_overlap_guards(self):
        import tempfile
        from src.book_cursor import DivideAndConquerDecoder
        from src.qa_agents import audit_page_deterministic, heal_page_autonomous

        raw_para_with_html = (
            "I.A. ATTACK MATRIX\n"
            "<table><tr><th colspan='2'>Level</th></tr><tr><th>1-3</th><th>4-6</th></tr>"
            "<tr><td>20</td><td>18</td></tr></table>\n"
            "Note<sub>1</sub>: Use d20.<br>See text."
        )
        cleaned = DivideAndConquerDecoder._clean_ocr_response(raw_para_with_html)
        self.assertNotIn("<table", cleaned.lower())
        self.assertNotIn("<sub", cleaned.lower())
        self.assertNotIn("<br", cleaned.lower())
        self.assertIn("*Level*", cleaned)
        self.assertIn("| 1-3 | 4-6 |", cleaned)
        self.assertIn("| 20 | 18 |", cleaned)

        # Agent 1 flags BOTH raw_html_leak AND art_overlaps_text_or_table; Agent 2 compiles HTML at 0 GPU cost!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "layouts").mkdir()
            (root / "pages_decoded").mkdir()
            lay = {
                "page_metadata": {"source_width": 800, "source_height": 1000},
                "blocks": [
                    {"id": "block_1", "role": "illustration", "reading_order": 1, "bbox": [10, 400, 720, 560]},
                    {"id": "block_2", "role": "paragraph", "reading_order": 2, "bbox": [15, 480, 320, 550]},
                ],
            }
            dec = {
                "page_id": "p-75",
                "blocks": [
                    {"id": "p-75:block_1", "role": "illustration", "asset_path": "", "content": "![Art](a.webp)\n" + "x" * 450},
                    {"id": "p-75:block_2", "role": "paragraph", "content": raw_para_with_html},
                ],
            }
            (root / "layouts" / "layout_p-75.json").write_text(json.dumps(lay), encoding="utf-8")
            (root / "pages_decoded" / "decoded_p-75.json").write_text(json.dumps(dec), encoding="utf-8")

            aud = audit_page_deterministic(dec, lay, book_root=root)
            codes = {i["code"] for i in aud["issues"]}
            self.assertIn("raw_html_leak", codes)
            self.assertIn("art_overlaps_text_or_table", codes)

            res = heal_page_autonomous("dmg", root, 75, review_entry={"status": "unreviewed"})
            self.assertTrue(any("compiled raw HTML" in a for a in res["actions_taken"]))
            fixed_dec = json.loads((root / "pages_decoded" / "decoded_p-75.json").read_text(encoding="utf-8"))
            self.assertNotIn("<table", fixed_dec["blocks"][1]["content"].lower())
            # Page still stays flagged because of art_overlaps_text_or_table for human spot-check!
            self.assertEqual(res["recommended_status"], "flagged")

    def test_grouped_header_encoding_flattens_html_colspan_and_sparse_markdown_with_notes(self):
        from src.book_cursor import DivideAndConquerDecoder

        # Strategy 1 (single_span_to_pre_note): 1 super-header spanning cols - 1 -> extracted to pre_notes!
        html_tbl = (
            "<table>"
            "<tr><th rowspan='2'>Die</th><th colspan='3'>Group</th></tr>"
            "<tr><th>a</th><th>b</th><th>c</th></tr>"
            "<tr><td>01-50</td><td>10</td><td>20</td><td>30</td></tr>"
            "<tr><td>51-00</td><td>40</td><td>50</td><td>60</td></tr>"
            "</table>\n* Note: Add +1 for magical weapons."
        )
        md1, st1 = DivideAndConquerDecoder._merge_markdown_table_slices([html_tbl])
        self.assertNotIn("<table", md1.lower())
        self.assertNotIn("<tr", md1.lower())
        self.assertEqual(st1["header_strategy"], "single_span_to_pre_note")
        self.assertEqual(st1["pre_notes"], ["*Group*"])
        self.assertEqual(st1["headers"], ["Die", "a", "b", "c"])
        self.assertEqual(len(st1["rows"]), 2)
        self.assertEqual(st1["rows"][0], ["01-50", "10", "20", "30"])
        self.assertEqual(st1["notes"], ["* Note: Add +1 for magical weapons."])
        self.assertIn("*Group*", md1)
        self.assertIn("* Note: Add +1 for magical weapons.", md1)

        # Strategy 1 + Left-Shift Recovery (exact DMG p-75 Cleric Attack Matrix failure mode!)
        p75_shifted = (
            "| Opponent Armor Class | 20-sided Die Score to Hit by Level of Attacker |  |  |  |  |  |  |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
            "| 1-3 | 4-6 | 7-9 | 10-12 | 13-15 | 16-18 | 19+ |  |\n"
            "| -10 | 25 | 23 | 21 | 20 | 20 | 20 | 19 |\n"
            "| -9 | 24 | 22 | 20 | 20 | 20 | 19 | 18 |"
        )
        md_p75, st_p75 = DivideAndConquerDecoder._merge_markdown_table_slices([p75_shifted])
        self.assertEqual(st_p75["header_strategy"], "single_span_to_pre_note")
        self.assertEqual(st_p75["pre_notes"], ["*20-sided Die Score to Hit by Level of Attacker*"])
        self.assertEqual(st_p75["headers"], ["Opponent Armor Class", "1-3", "4-6", "7-9", "10-12", "13-15", "16-18", "19+"])
        self.assertEqual(len(st_p75["rows"]), 2)
        self.assertEqual(st_p75["rows"][0], ["-10", "25", "23", "21", "20", "20", "20", "19"])

        # Strategy 2 (keyed_group_legend): >=2 distinct long group labels -> compact A/B legend pre_note!
        multi_long = (
            "<table>"
            "<tr><th rowspan='2'>AC</th><th colspan='2'>Magic-Users &amp; Illusionists</th><th colspan='2'>Clerics &amp; Druids</th></tr>"
            "<tr><th>1-5</th><th>6-10</th><th>1-3</th><th>4-6</th></tr>"
            "<tr><td>10</td><td>11</td><td>9</td><td>10</td><td>8</td></tr>"
            "</table>"
        )
        md_keyed, st_keyed = DivideAndConquerDecoder._merge_markdown_table_slices([multi_long])
        self.assertEqual(st_keyed["header_strategy"], "keyed_group_legend")
        self.assertEqual(st_keyed["headers"], ["AC", "A: 1-5", "A: 6-10", "B: 1-3", "B: 4-6"])
        self.assertEqual(st_keyed["group_legend"], {"A": "Magic-Users &amp; Illusionists", "B": "Clerics &amp; Druids"})
        self.assertTrue(any("**Column Groups:**" in pn for pn in st_keyed["pre_notes"]))
        self.assertIn("**Column Groups:**", md_keyed)

        # Strategy 3 (flat_prefix): >=2 short distinct group labels (<=14 chars) -> direct inline `Group: Sub`!
        multi_short = (
            "| | Arctic | | Temperate | |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| Die | Plain | Scrub | Plain | Scrub |\n"
            "| 01-50 | Wolf | Bear | Deer | Boar |\n"
            "| 51-00 | Yeti | Elk | Fox | Hawk |"
        )
        md_flat, st_flat = DivideAndConquerDecoder._merge_markdown_table_slices([multi_short])
        self.assertEqual(st_flat["header_strategy"], "flat_prefix")
        self.assertEqual(st_flat["headers"], ["Die", "Arctic: Plain", "Arctic: Scrub", "Temperate: Plain", "Temperate: Scrub"])
        self.assertEqual(st_flat["pre_notes"], [])

    def test_table_header_and_note_strategy_absorbs_detached_headers_and_small_slivers(self):
        from src.table_strategies import LayoutContext, SmallBlockMatrixStrategy, TableHeaderAndNoteStrategy

        w, h = 800, 1000
        body_mask = np.zeros((h, w), dtype=np.uint8)
        # Detached multi-column header bar above table (y=120..145, x=60..720) with 3 header clusters
        for x0, x1 in ((65, 180), (260, 420), (500, 710)):
            body_mask[122:142, x0:x1] = 1
        # Main table body (y=154..360, x=60..620)
        body_mask[156:358, 62:618] = 1
        # Small unmerged right-column sliver beside table (y=160..350, x=636..725)
        body_mask[162:348, 638:722] = 1
        # Unrelated wide prose paragraph well below (y=460..620)
        body_mask[462:618, 60:720] = 1

        ctx = LayoutContext(body_mask=body_mask, body_gray=None, page_w=w, page_h=h)
        leaves = [
            {"type": "leaf", "role": "header", "bbox": [60, 120, 720, 145], "density": 0.2},
            {"type": "leaf", "role": "table", "bbox": [60, 154, 620, 360], "density": 0.25},
            {"type": "leaf", "role": "paragraph", "bbox": [636, 160, 725, 350], "density": 0.2},
            {"type": "leaf", "role": "paragraph", "bbox": [60, 460, 720, 620], "density": 0.3},
        ]
        out = TableHeaderAndNoteStrategy().transform(leaves, ctx)
        self.assertEqual(len(out), 2)
        tbl = next(x for x in out if x["role"] == "table")
        self.assertEqual(tbl["bbox"], [60, 120, 725, 360])
        self.assertEqual(tbl["meta"]["absorbed_units"], 2)

        # Also verify 2-column narrow mini-table merges cleanly in SmallBlockMatrixStrategy
        mini_leaves = [
            {"type": "leaf", "role": "paragraph", "bbox": [60, 200, 160, 310], "density": 0.2},
            {"type": "leaf", "role": "paragraph", "bbox": [190, 202, 310, 308], "density": 0.2},
        ]
        out_mini = SmallBlockMatrixStrategy().transform(mini_leaves, ctx)
        self.assertEqual(len(out_mini), 1)
        self.assertEqual(out_mini[0]["role"], "table")

    def test_rationalizer_side_by_side_visual_diff_and_link_note_patch(self):
        import base64, io
        from PIL import Image
        from src.rationalizer import _render_rationalizer_overlay, apply_rationalization_fixes, rationalize_page

        portrait_img = Image.new("RGB", (600, 900), (255, 255, 255))
        layout = {
            "page_metadata": {"page_id": "p-74", "source_width": 600, "source_height": 900},
            "blocks": [
                {"id": "block_1", "role": "table", "reading_order": 1, "bbox": [40, 100, 560, 500]},
                {"id": "block_2", "role": "paragraph", "reading_order": 2, "bbox": [40, 515, 560, 560]},
            ],
        }
        b64 = _render_rationalizer_overlay(portrait_img, layout, max_dim=1180)
        self.assertIsNotNone(b64)
        decoded_im = Image.open(io.BytesIO(base64.b64decode(b64)))
        # Side-by-side of two 600x900 panels MUST be landscape (width > height)!
        self.assertGreater(decoded_im.width, decoded_im.height)

        class _StubLinkClient:
            def chat(self, *args, **kwargs):
                return json.dumps({
                    "makes_sense": False,
                    "confidence": 0.92,
                    "verdict": "block_2 is a table footnote for block_1.",
                    "issues": ["block_2 is an unlinked footnote below table block_1"],
                    "proposed_fixes": [
                        {"op": "link_note", "block_id": "block_2", "table_id": "block_1", "reason": "Footnote for table"}
                    ],
                })

        rep = rationalize_page(layout, {"page_id": "p-74", "blocks": []}, portrait_img, _StubLinkClient())
        self.assertTrue(rep["visual_diff_side_by_side"])
        link_fixes = [f for f in rep["proposed_fixes"] if f["op"] == "link_note"]
        self.assertEqual(len(link_fixes), 1)

        updated, _reocr, _log = apply_rationalization_fixes(layout, link_fixes, work_img=portrait_img)
        b2 = next(b for b in updated if b["id"] == "block_2")
        self.assertEqual(b2["role"], "note_or_legend")
        self.assertEqual(b2["relates_to"], "block_1")

    def test_refresh_unedited_preview_protects_verified_and_manual_layouts(self):
        import json, tempfile
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        import server

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            bdir = ws / "sample"
            (bdir / "layouts").mkdir(parents=True)
            (bdir / "pages_decoded").mkdir(parents=True)

            # p-1: verified; p-2: human_edited_layout; p-3: human_edited OCR; p-4: unedited!
            (bdir / "review_state.json").write_text(json.dumps({"p-1": {"status": "verified"}}), encoding="utf-8")
            (bdir / "layouts" / "layout_p-2.json").write_text(
                json.dumps({"page_metadata": {"human_edited_layout": True}, "blocks": []}), encoding="utf-8"
            )
            (bdir / "pages_decoded" / "decoded_p-3.json").write_text(
                json.dumps({"page_id": "p-3", "human_edited": True, "blocks": []}), encoding="utf-8"
            )
            (bdir / "layouts" / "layout_p-4.json").write_text(
                json.dumps({"page_metadata": {"human_edited_layout": False}, "blocks": []}), encoding="utf-8"
            )

            with patch.object(server, "WORKSPACE_DIR", ws), patch.object(server, "get_book_page_count", return_value=4):
                client = TestClient(server.app)
                r = client.get("/api/books/sample/refresh-unedited-preview")
                self.assertEqual(r.status_code, 200)
                data = r.json()
                self.assertEqual(data["protected_count"], 3)
                self.assertEqual(data["refreshable_count"], 1)

    def test_grey_band_strategy_rejects_antialiased_prose_and_masks_dark_art(self):
        # 1. Anti-aliased prose lines on white paper (bh=7px, alternating dark text & white word spaces)
        # must NEVER trigger GreyBandTableStrategy (regression guard for DMG p-32, p-54, p-69!).
        gray = np.full((600, 800), 254, dtype=np.uint8)
        ink = np.zeros((600, 800), dtype=np.uint8)
        for y0 in range(40, 480, 14):
            for cx in range(35, 370, 18):
                gray[y0 : y0 + 7, cx : cx + 10] = 200  # anti-aliased glyph halo
                gray[y0 + 1 : y0 + 6, cx + 2 : cx + 8] = 60  # dark stroke
                ink[y0 + 1 : y0 + 6, cx + 2 : cx + 8] = 1
        self.assertEqual(GreyBandTableStrategy().detect(ink, gray), [])

        # 2. Left-column grey shaded table next to a dark pen-and-ink illustration on the right
        # must NOT bridge across the column gutter into the illustration (DMG p-177 / p-187 guard!).
        gray2 = np.full((600, 800), 254, dtype=np.uint8)
        ink2 = np.zeros((600, 800), dtype=np.uint8)
        for y0 in (80, 160, 240):
            gray2[y0 : y0 + 36, 20:380] = 212
            ink2[y0 + 8 : y0 + 16, 40:340:30] = 1
            # Unshaded alternating rows between shaded bands
            if y0 < 240:
                ink2[y0 + 44 : y0 + 52, 40:340:25] = 1
                ink2[y0 + 60 : y0 + 68, 40:340:25] = 1
        # Dark hatched illustration in right column (x=420..760)
        gray2[60:320, 420:760] = 215
        gray2[60:320:3, 420:760] = 35
        ink2[60:320:3, 420:760] = 1
        boxes = GreyBandTableStrategy().detect(ink2, gray2, art_boxes=[[420, 60, 760, 320]])
        self.assertEqual(len(boxes), 1)
        self.assertLessEqual(boxes[0][2], 410)  # Stopped cleanly before right-column art!

    def test_clean_ocr_response_repairs_truncated_html_table(self):
        from src.book_cursor import DivideAndConquerDecoder

        raw = (
            "<table><thead><tr><th>Creature</th><th>Plain</th><th>Forest</th></tr></thead>"
            "<tbody><tr><td>Wolf</td><td>91-00</td><td>86-95</td></tr>"
            "<tr><td>Yeti</td><td>—</td><td>—</td"
        )
        cleaned = DivideAndConquerDecoder._clean_ocr_response(raw)
        self.assertNotIn("<", cleaned)
        self.assertIn("| Creature | Plain | Forest |", cleaned)
        self.assertIn("| Wolf | 91-00 | 86-95 |", cleaned)
        self.assertIn("| Yeti | — | — |", cleaned)

    def test_sync_layout_after_coalesced_decode_preserves_custom_reading_order(self):
        import json, tempfile
        from unittest.mock import patch
        import server

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            (ws / "sample" / "layouts").mkdir(parents=True)
            # block_user_99 sits at END of layout["blocks"] array, but has reading_order=2!
            layout = {
                "page_metadata": {"page_id": "p-33", "total_reading_blocks": 4},
                "blocks": [
                    {"id": "block_1", "role": "running_header", "reading_order": None, "bbox": [0, 0, 100, 10], "meta": {"highres_bbox": [0, 0, 100, 10]}},
                    {"id": "block_2", "role": "paragraph", "reading_order": 1, "bbox": [0, 20, 100, 40], "meta": {"highres_bbox": [0, 20, 100, 40]}},
                    {"id": "block_3", "role": "paragraph", "reading_order": 3, "bbox": [0, 60, 100, 80], "meta": {"highres_bbox": [0, 60, 100, 80]}},
                    {"id": "block_4", "role": "paragraph", "reading_order": 4, "bbox": [0, 85, 100, 100], "meta": {"highres_bbox": [0, 85, 100, 100]}},
                    {"id": "block_user_99", "role": "list", "reading_order": 2, "bbox": [0, 42, 100, 58], "meta": {"highres_bbox": [0, 42, 100, 58]}},
                ],
            }
            page_doc = {
                "blocks": [
                    {
                        "id": "p-33:block_3",
                        "role": "paragraph",
                        "bbox": [0, 60, 100, 100],
                        "highres_bbox": [0, 60, 100, 100],
                        "merged_block_ids": ["block_3", "block_4"],
                    }
                ]
            }
            with patch.object(server, "WORKSPACE_DIR", ws):
                server._sync_layout_after_coalesced_decode("sample", 33, layout, page_doc)
                saved = json.loads((ws / "sample" / "layouts" / "layout_p-33.json").read_text(encoding="utf-8"))
                body = [(b["id"], b["reading_order"]) for b in saved["blocks"] if b["reading_order"] is not None]
                self.assertEqual(body, [("block_2", 1), ("block_user_99", 2), ("block_3", 3)])

    def test_fuzzy_table_slice_header_deduplication(self):
        from src.book_cursor import DivideAndConquerDecoder

        slice1 = (
            "| Creature Type | Plain | Rough* | Marsh |\n"
            "| --- | --- | --- | --- |\n"
            "| Bear, brown | — | 01-05 | — |"
        )
        # Slice 2 repeats the header with slight OCR drift (`Creature` & `Rough` missing `*`)
        slice2 = (
            "| Creature | Plain | Rough | Marsh |\n"
            "| --- | --- | --- | --- |\n"
            "| Wolf | 91-00 | 81-90 | — |"
        )
        merged_md, st = DivideAndConquerDecoder._merge_markdown_table_slices([slice1, slice2])
        self.assertEqual(len(st["rows"]), 2)
        self.assertEqual(st["rows"][0][0], "Bear, brown")
        self.assertEqual(st["rows"][1][0], "Wolf")
        self.assertEqual(merged_md.lower().count("| plain |"), 1)

    def test_canonical_markdown_parses_to_semantic_blocks_and_enters_vector_index(self):
        from src.book_cursor import get_effective_page_blocks
        from src.semantic_index import build_semantic_chunks, load_metanyms_config

        canon_md = (
            "## HIRELINGS *(p. 32)*\n\n"
            "### SAGE SPECIAL FIELDS\n\n"
            "- Fauna\n"
            "  - Mammals\n"
            "- Flora\n\n"
            "*Merged Encounter Table*\n\n"
            "| Roll | Creature |\n"
            "| --- | --- |\n"
            "| 01-50 | Orc |\n"
            "| 51-00 | Ogre |\n\n"
            "![Sage Reading Scroll](assets/p-32_block_6.webp)\n\n"
            "> Footnote about sage fees.\n"
        )
        pdoc = {
            "page_id": "p-33",
            "pdf_page": 33,
            "printed_page": 32,
            "running_headers": ["HIRELINGS"],
            "canonical_markdown": canon_md,
            "blocks": [
                {
                    "id": "p-33:block_6",
                    "role": "illustration",
                    "asset_path": "assets/p-32_block_6.webp",
                    "structured_visual": {"title": "Sage Reading Scroll", "visual_type": "artwork"},
                    "citation": {"book_id": "dmg", "pdf_page": 33, "printed_page": 32},
                    "content": "![Sage](assets/p-32_block_6.webp)",
                }
            ],
        }
        eff = get_effective_page_blocks(pdoc)
        roles = [b["role"] for b in eff]
        self.assertEqual(roles, ["header", "list", "table", "illustration", "footnote"])
        tbl_b = next(b for b in eff if b["role"] == "table")
        self.assertEqual(tbl_b["structured_table"]["headers"], ["Roll", "Creature"])
        self.assertEqual(len(tbl_b["structured_table"]["rows"]), 2)
        art_b = next(b for b in eff if b["role"] == "illustration")
        self.assertEqual(art_b["id"], "p-33:block_6")
        self.assertEqual(art_b["structured_visual"]["title"], "Sage Reading Scroll")

        # Verify canonical_markdown flows directly into Stage 2 semantic chunks!
        book_json = {"book_id": "dmg", "pages": [pdoc]}
        nodes, _edges = build_semantic_chunks(book_json, {}, load_metanyms_config())
        tbl_nodes = [n for n in nodes if n["node_type"] == "table"]
        self.assertEqual(len(tbl_nodes), 1)
        self.assertIn("Ogre", tbl_nodes[0]["content_markdown"])

    def test_canonical_markdown_lock_patch_reset_and_merge_tables_endpoints(self):
        import json, tempfile
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        import server

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            bdir = ws / "sample"
            (bdir / "layouts").mkdir(parents=True)
            (bdir / "pages_decoded").mkdir(parents=True)
            (bdir / "layouts" / "layout_p-33.json").write_text(
                json.dumps({
                    "page_metadata": {"page_id": "p-33", "total_reading_blocks": 3},
                    "blocks": [
                        {"id": "block_1", "role": "paragraph", "reading_order": 1, "bbox": [0, 0, 100, 30], "meta": {"highres_bbox": [0, 0, 100, 30]}},
                        {"id": "block_2", "role": "table", "reading_order": 2, "bbox": [0, 40, 100, 80], "meta": {"highres_bbox": [0, 40, 100, 80]}},
                        {"id": "block_3", "role": "table", "reading_order": 3, "bbox": [0, 90, 100, 130], "meta": {"highres_bbox": [0, 90, 100, 130]}},
                    ],
                }),
                encoding="utf-8",
            )
            (bdir / "pages_decoded" / "decoded_p-33.json").write_text(
                json.dumps({
                    "page_id": "p-33",
                    "pdf_page": 33,
                    "printed_page": 32,
                    "running_headers": ["HIRELINGS"],
                    "blocks": [
                        {"id": "p-33:block_1", "role": "paragraph", "reading_order": 1, "content": "Original sage text.", "citation": {"book_id": "sample", "pdf_page": 33, "printed_page": 32}},
                        {"id": "p-33:block_2", "role": "table", "reading_order": 2, "content": "| Roll | Item |\n| --- | --- |\n| 1 | Sword |", "citation": {"book_id": "sample", "pdf_page": 33, "printed_page": 32}},
                        {"id": "p-33:block_3", "role": "table", "reading_order": 3, "content": "| Roll* | Item |\n| --- | --- |\n| 2 | Shield |", "citation": {"book_id": "sample", "pdf_page": 33, "printed_page": 32}},
                    ],
                }),
                encoding="utf-8",
            )

            with patch.object(server, "WORKSPACE_DIR", ws):
                client = TestClient(server.app)
                # 1. Save Canonical Raw MD
                r1 = client.put("/api/books/sample/page/33/content", json={
                    "blocks": [],
                    "canonical_markdown": "Original sage text.\n\n| Roll | Item |\n| --- | --- |\n| 1 | Sword |\n| 2 | Shield |",
                })
                self.assertEqual(r1.status_code, 200)
                self.assertIn("Shield", r1.json()["decoded"]["canonical_markdown"])

                # 2. Edit a block with canonical_action="keep" -> Canonical MD is NOT obliterated!
                r2 = client.put("/api/books/sample/page/33/content", json={
                    "blocks": [{"id": "p-33:block_1", "content": "Updated sage text."}],
                    "canonical_action": "keep",
                })
                self.assertEqual(r2.status_code, 200)
                self.assertIn("Original sage text.", r2.json()["decoded"]["canonical_markdown"])

                # 3. Edit block with canonical_action="patch" -> surgically updates inside Canonical MD!
                r3 = client.put("/api/books/sample/page/33/content", json={
                    "blocks": [{"id": "p-33:block_1", "content": "Patched sage text."}],
                    "canonical_action": "patch",
                })
                self.assertEqual(r3.status_code, 200)
                # Note: block_1 was already "Updated sage text." in step 2; test patching from current block text!
                r3b = client.put("/api/books/sample/page/33/content", json={
                    "blocks": [{"id": "p-33:block_1", "content": "Original sage text."}],
                    "canonical_action": "keep",
                })
                self.assertEqual(r3b.status_code, 200)
                r3c = client.put("/api/books/sample/page/33/content", json={
                    "blocks": [{"id": "p-33:block_1", "content": "Patched sage text."}],
                    "canonical_action": "patch",
                })
                self.assertEqual(r3c.status_code, 200)
                self.assertIn("Patched sage text.", r3c.json()["decoded"]["canonical_markdown"])
                self.assertIn("Shield", r3c.json()["decoded"]["canonical_markdown"])

                # 4. Reset Canonical MD explicitly
                r4 = client.delete("/api/books/sample/page/33/canonical")
                self.assertEqual(r4.status_code, 200)
                self.assertNotIn("canonical_markdown", r4.json()["decoded"])

                # 5. Merge 2 split table blocks (fuzzy header dedup!)
                r5 = client.post("/api/books/sample/page/33/merge-table-blocks", json={"block_ids": ["block_2", "block_3"]})
                self.assertEqual(r5.status_code, 200)
                tbls = [b for b in r5.json()["decoded"]["blocks"] if b["role"] == "table"]
                self.assertEqual(len(tbls), 1)
                self.assertIn("Sword", tbls[0]["content"])
                self.assertIn("Shield", tbls[0]["content"])
                self.assertEqual(tbls[0]["content"].lower().count("| item |"), 1)


if __name__ == "__main__":
    unittest.main()
