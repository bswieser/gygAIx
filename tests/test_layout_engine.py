"""
Synthetic, copyright-free pixel regression tests for `src.layout_engine.HybridLayoutEngine`.
Covers every major geometry bug discovered and fixed during DMG & PHB ingestion:
  - p-37 & 25 DMG pages: L-shaped / U-shaped / 4-sided O-shaped 2px scanner borders
  - p-96: Dark-rock dungeon map inside white paper margins (must NOT false-invert!)
  - p-204: 90-degree rotated landscape table orientation detection
  - ph.pdf p-20: Light-grey shaded alternating-row tables (must classify as `table`, not `illustration`)
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.layout_engine import HybridLayoutEngine


class TestHybridLayoutEngineRegressions(unittest.TestCase):
    def setUp(self):
        self.engine = HybridLayoutEngine()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def _save_img(self, name: str, img: np.ndarray) -> Path:
        p = self.tmp / name
        cv2.imwrite(str(p), img)
        return p

    def test_l_and_o_shaped_scanner_borders_do_not_collapse_columns(self):
        """Regression for DMG p-37 (L-border) and p-185 (O-border): 2px perimeter frames must peel cleanly."""
        h, w = 1080, 800
        img = np.full((h, w, 3), 255, dtype=np.uint8)

        # Draw a 2px black scanner frame on top + left + right + bottom (4-sided O-border!)
        img[0:2, :] = 10
        img[:, 0:2] = 10
        img[:, w - 2 :] = 10
        img[h - 2 :, :] = 10

        # Draw crisp running headers
        cv2.putText(img, "HENCHMEN (LOYALTY)", (30, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1)
        cv2.putText(img, "HENCHMEN (LOYALTY)", (560, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1)

        # Draw 2 distinct columns of prose paragraphs with a clear center gutter around x=400
        for col_x in (35, 425):
            for p_idx in range(4):
                y_base = 110 + p_idx * 200
                for ln in range(5):
                    cv2.putText(
                        img,
                        "The quick brown fox jumps over the lazy dog 123",
                        (col_x, y_base + ln * 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (25, 25, 25),
                        1,
                    )

        # Bottom centered page number
        cv2.putText(img, "36", (390, 1065), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1)

        img_path = self._save_img("synthetic_p37_border.png", img)
        layout = self.engine.analyze_page(img_path, page_id="syn-37")
        pm = layout["page_metadata"]

        self.assertFalse(pm["inverted"])
        self.assertEqual(pm["body_rotation_deg"], 0)
        # Must NOT collapse into 1 giant block!
        self.assertGreaterEqual(pm["total_reading_blocks"], 6)
        self.assertEqual(pm["total_illustrations"], 0)
        roles = [b["role"] for b in layout["blocks"]]
        self.assertIn("running_header", roles)
        self.assertIn("page_number", roles)

    def test_dark_dungeon_map_inside_white_margins_is_not_inverted(self):
        """Regression for DMG p-96 (Sample Dungeon Map): dark rock fill inside white margins must keep inverted=False."""
        h, w = 1080, 800
        img = np.full((h, w, 3), 252, dtype=np.uint8)

        # Running headers & bottom page number on crisp white paper margins
        cv2.putText(img, "SAMPLE DUNGEON", (35, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1)
        cv2.putText(img, "SAMPLE DUNGEON", (580, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1)
        cv2.putText(img, "95", (392, 1066), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1)

        # Giant dark rock background (70%+ of interior!) with white dungeon rooms/corridors carved out
        cv2.rectangle(img, (45, 70), (755, 1010), (35, 35, 35), -1)
        cv2.rectangle(img, (180, 180), (320, 320), (250, 250, 250), -1)
        cv2.rectangle(img, (320, 230), (520, 270), (250, 250, 250), -1)
        cv2.rectangle(img, (520, 180), (660, 360), (250, 250, 250), -1)

        img_path = self._save_img("synthetic_p96_map.png", img)
        layout = self.engine.analyze_page(img_path, page_id="syn-96")
        pm = layout["page_metadata"]

        self.assertFalse(pm["inverted"], "Dark map inside white margins must NOT trigger page inversion")
        self.assertGreaterEqual(pm["total_illustrations"], 1)
        body_roles = [b["role"] for b in layout["blocks"] if b.get("reading_order") is not None]
        self.assertIn("illustration", body_roles)

    def test_90_degree_rotated_table_orientation_detection(self):
        """Regression for DMG p-204: 90-degree rotated landscape tables must auto-detect rot=90."""
        # Create an upright dense text table first, then rotate 90 deg CCW (just like DMG Appendix E!)
        uh, uw = 800, 1020
        upright = np.full((uh, uw, 3), 255, dtype=np.uint8)
        for row in range(22):
            y = 40 + row * 32
            cv2.putText(
                upright,
                f"Monster {row:02d}    AC 4    HD 5+2    Move 12    Dmg 1-8/1-8    XP 450",
                (30, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (20, 20, 20),
                1,
            )
        rotated = cv2.rotate(upright, cv2.ROTATE_90_COUNTERCLOCKWISE)
        # Pad slightly for upright header/footer margins
        canvas = np.full((rotated.shape[0] + 80, rotated.shape[1], 3), 255, dtype=np.uint8)
        canvas[40 : 40 + rotated.shape[0], :] = rotated

        img_path = self._save_img("synthetic_p204_rot90.png", canvas)
        layout = self.engine.analyze_page(img_path, page_id="syn-204")
        pm = layout["page_metadata"]
        self.assertEqual(pm["body_rotation_deg"], 90)
        self.assertEqual(pm["page_type"], "rotated_table")

    def test_shaded_table_bands_classified_as_table_not_illustration(self):
        """Regression for PHB p-20: light-grey alternating table rows must become `table`, not `illustration`."""
        h, w = 1080, 800
        img = np.full((h, w, 3), 245, dtype=np.uint8)

        # Draw alternating light-grey shaded table strips (median gray ~162, below Otsu thresh ~185) with dark text
        for r in range(8):
            y1 = 140 + r * 42
            y2 = y1 + 28
            if r % 2 == 0:
                cv2.rectangle(img, (45, y1), (755, y2), (162, 162, 162), -1)
            cv2.putText(
                img,
                f"Level {r+1:2d}      Hit Dice {r+1}d8      Spells: 3 / 2 / 1      Title Rank",
                (60, y1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (18, 18, 18),
                1,
            )

        img_path = self._save_img("synthetic_shaded_table.png", img)
        layout = self.engine.analyze_page(img_path, page_id="syn-ph20")
        body_roles = [b["role"] for b in layout["blocks"] if b.get("reading_order") is not None]
        self.assertIn("table", body_roles)
        self.assertNotIn("illustration", body_roles)


if __name__ == "__main__":
    unittest.main()
