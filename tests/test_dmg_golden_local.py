"""
Opt-in Local BYOB Regression Suite for real scanned DMG pages.
Automatically skipped on CI or fresh clones where copyrighted `dmg/` scans are not present.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from src.layout_engine import HybridLayoutEngine

ROOT = Path(__file__).resolve().parent.parent
DMG_DIR = ROOT / "dmg"
HAS_DMG = (DMG_DIR / "p-37" / "p-37.jpg").exists() and (DMG_DIR / "p-204" / "p-204.jpg").exists()


@unittest.skipUnless(HAS_DMG, "BYOB local dmg/ scans not present (skipped safely on CI)")
class TestDMGGoldenLocalRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = HybridLayoutEngine()

    def _analyze(self, pnum: int) -> dict:
        jpg = DMG_DIR / f"p-{pnum}" / f"p-{pnum}.jpg"
        hi = DMG_DIR / f"p-{pnum}" / "original" / f"dmg-{pnum}.png"
        return self.engine.analyze_page(jpg, page_id=f"p-{pnum}", highres_path=hi if hi.exists() else jpg)

    def test_golden_archetypes(self):
        # p-1: full-page color cover
        l1 = self._analyze(1)
        self.assertEqual(l1["page_metadata"]["page_type"], "cover_or_full_plate")

        # p-37: previously collapsed to 1 block due to L-border -> must yield 20+ blocks & 1 illustration
        l37 = self._analyze(37)
        self.assertGreaterEqual(l37["page_metadata"]["total_reading_blocks"], 20)
        self.assertEqual(l37["page_metadata"]["total_illustrations"], 1)

        # p-96: Sample Dungeon Map -> must NOT false-invert
        l96 = self._analyze(96)
        self.assertFalse(l96["page_metadata"]["inverted"])
        self.assertEqual(l96["page_metadata"]["total_illustrations"], 1)

        # p-204: 90-degree rotated Appendix E monster table
        l204 = self._analyze(204)
        self.assertEqual(l204["page_metadata"]["body_rotation_deg"], 90)
        self.assertEqual(l204["page_metadata"]["page_type"], "rotated_table")

        # p-230: Darlene illustration preserved (not cropped) + glossary blocks intact
        l230 = self._analyze(230)
        self.assertEqual(l230["page_metadata"]["total_illustrations"], 1)
        self.assertGreaterEqual(l230["page_metadata"]["total_reading_blocks"], 8)


if __name__ == "__main__":
    unittest.main()
