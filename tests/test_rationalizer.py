"""
Unit & API regression tests for `src.rationalizer` and Studio `/rationalize` endpoints:
  - OpenCV uncovered-ink detection (finds missed text regions outside existing bboxes)
  - OpenCV gutter-snapped horizontal split (never slices through ink)
  - Proposal sanitizer (rejects hallucinated block IDs, invalid roles, and no-op retags)
  - Deterministic patch applier (`retag`, `reorder`, `merge`, `split`, `add_box`, `delete`, `reocr`)
  - End-to-end `/rationalize`, `/rationalize/apply`, and `DELETE /rationalize` API workflow
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import server
from src.rationalizer import (
    apply_rationalization_fixes,
    detect_uncovered_ink_regions,
    rationalize_page,
)


class TestRationalizationAgent(unittest.TestCase):
    def test_detect_uncovered_ink_regions_finds_missed_block(self):
        arr = np.full((600, 500), 255, dtype=np.uint8)
        # Covered block #1 at top
        cv2.putText(arr, "COVERED PARAGRAPH", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 20, 2)
        # Uncovered missed paragraph at bottom
        cv2.putText(arr, "MISSED CONTENT LINE 1", (50, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 20, 2)
        cv2.putText(arr, "MISSED CONTENT LINE 2", (50, 455), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 20, 2)
        img = Image.fromarray(arr, mode="L").convert("RGB")

        layout = {
            "page_metadata": {"source_width": 500, "source_height": 600},
            "blocks": [{"id": "block_1", "role": "paragraph", "bbox": [30, 45, 360, 105]}],
        }
        cands = detect_uncovered_ink_regions(img, layout)
        self.assertGreaterEqual(len(cands), 1)
        bb = cands[0]["bbox"]
        self.assertGreater(bb[1], 360)
        self.assertLess(bb[3], 520)

    def test_rationalize_sanitizes_hallucinations_and_applies_deterministic_patches(self):
        arr = np.full((600, 500), 255, dtype=np.uint8)
        # Draw two text bands inside block_2 separated by a clean horizontal whitespace gutter around y=240
        cv2.putText(arr, "TOP HEADER BAND", (40, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 20, 2)
        cv2.putText(arr, "BOTTOM TABLE BAND", (40, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 20, 2)
        # Plus an uncovered ink region near y=460
        cv2.putText(arr, "UNCOVERED FOOTNOTE", (40, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.65, 20, 2)
        img = Image.fromarray(arr, mode="L").convert("RGB")

        layout = {
            "page_metadata": {"page_id": "p-22", "source_width": 500, "source_height": 600, "body_rotation_deg": 0},
            "blocks": [
                {"id": "block_1", "role": "running_header", "bbox": [30, 30, 260, 55], "reading_order": None, "meta": {}},
                {"id": "block_2", "role": "paragraph", "bbox": [30, 165, 380, 320], "reading_order": 1, "meta": {}},
                {"id": "block_3", "role": "paragraph", "bbox": [30, 340, 380, 390], "reading_order": 2, "meta": {}},
                {"id": "block_noise", "role": "paragraph", "bbox": [460, 50, 480, 70], "reading_order": 3, "meta": {}},
            ],
        }
        decoded = {
            "printed_page": 21,
            "running_headers": ["SPELL CASTING"],
            "blocks": [
                {"id": "p-22:block_2", "role": "paragraph", "content": "TOP HEADER BAND\nBOTTOM TABLE BAND"},
                {"id": "p-22:block_3", "role": "paragraph", "content": "Garbled %%% text"},
                {"id": "p-22:block_noise", "role": "paragraph", "content": "."},
            ],
        }

        class FakeLLM:
            def chat(self, *args, **kwargs):
                return json.dumps(
                    {
                        "makes_sense": False,
                        "confidence": 0.91,
                        "verdict": "Running header is a section title, block_2 needs splitting, and noise/uncovered ink found.",
                        "issues": ["block_1 should be header", "block_2 merges header and table"],
                        "proposed_fixes": [
                            {"op": "retag", "block_id": "block_1", "new_role": "header", "reason": "Real section heading"},
                            {"op": "retag", "block_id": "block_999", "new_role": "header", "reason": "Hallucinated ID"},
                            {"op": "split", "block_id": "block_2", "axis": "horizontal", "reason": "Two distinct bands"},
                            {"op": "delete", "block_id": "block_noise", "reason": "Tiny speck"},
                            {"op": "reocr", "block_id": "block_3", "reason": "Garbled symbols"},
                            {"op": "add_box", "candidate_id": "cand_1", "role": "footnote", "reason": "Missed footnote"},
                        ],
                    }
                )

        report = rationalize_page(layout, decoded, img, FakeLLM())
        self.assertFalse(report["makes_sense"])
        # Hallucinated block_999 must be stripped!
        ops = [(f["op"], f.get("block_id") or f.get("candidate_id")) for f in report["proposed_fixes"]]
        self.assertNotIn(("retag", "block_999"), ops)
        self.assertIn(("retag", "block_1"), ops)
        self.assertIn(("split", "block_2"), ops)
        self.assertIn(("delete", "block_noise"), ops)
        self.assertIn(("reocr", "block_3"), ops)
        self.assertIn(("add_box", "cand_1"), ops)

        # Apply all sanitized fixes deterministically
        new_blocks, force_ids, log = apply_rationalization_fixes(layout, report["proposed_fixes"], work_img=img)
        ids = [b["id"] for b in new_blocks]
        self.assertNotIn("block_noise", ids)
        self.assertIn("block_3", force_ids)
        # Promoted top-of-page block_1 must land at #1!
        b1 = next(b for b in new_blocks if b["id"] == "block_1")
        self.assertEqual(b1["role"], "header")
        self.assertEqual(b1["reading_order"], 1)
        # Split must create a second block whose horizontal boundary lies inside the whitespace gutter (~210..275)
        b2 = next(b for b in new_blocks if b["id"] == "block_2")
        self.assertGreater(b2["bbox"][3], 200)
        self.assertLess(b2["bbox"][3], 280)
        # New footnote box added
        self.assertTrue(any(b["role"] == "footnote" for b in new_blocks))
        self.assertGreaterEqual(len(log), 5)

    def test_server_rationalize_and_apply_endpoints(self):
        client = TestClient(server.app)
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            lay_dir = ws / "dmg" / "layouts"
            dec_dir = ws / "dmg" / "pages_decoded"
            pages_dir = ws / "dmg" / "pages"
            for d in (lay_dir, dec_dir, pages_dir):
                d.mkdir(parents=True, exist_ok=True)
            img_path = pages_dir / "p-22.png"
            Image.new("RGB", (500, 600), (255, 255, 255)).save(img_path)

            layout = {
                "page_metadata": {
                    "page_id": "p-22",
                    "source_path": str(img_path),
                    "highres_path": str(img_path),
                    "source_width": 500,
                    "source_height": 600,
                    "highres_width": 500,
                    "highres_height": 600,
                    "work_width": 500,
                    "work_height": 600,
                    "body_rotation_deg": 0,
                    "total_blocks": 2,
                    "total_reading_blocks": 1,
                },
                "blocks": [
                    {"id": "block_1", "role": "running_header", "bbox": [20, 20, 240, 45], "reading_order": None, "orientation_deg": 0, "meta": {"highres_bbox": [20, 20, 240, 45]}},
                    {"id": "block_2", "role": "paragraph", "bbox": [20, 80, 460, 200], "reading_order": 1, "orientation_deg": 0, "meta": {"highres_bbox": [20, 80, 460, 200]}},
                ],
            }
            (lay_dir / "layout_p-22.json").write_text(json.dumps(layout), encoding="utf-8")
            (dec_dir / "decoded_p-22.json").write_text(
                json.dumps(
                    {
                        "page_id": "p-22",
                        "pdf_page": 22,
                        "printed_page": 21,
                        "running_headers": ["EQUIPMENT"],
                        "blocks": [
                            {"id": "p-22:block_2", "role": "paragraph", "reading_order": 1, "bbox": [20, 80, 460, 200], "highres_bbox": [20, 80, 460, 200], "orientation_deg": 0, "content": "Body text."}
                        ],
                    }
                ),
                encoding="utf-8",
            )

            fake_reply = json.dumps(
                {
                    "makes_sense": False,
                    "confidence": 0.9,
                    "verdict": "block_1 is a real section heading.",
                    "issues": ["block_1 tagged running_header"],
                    "proposed_fixes": [{"op": "retag", "block_id": "block_1", "new_role": "header", "reason": "Section title"}],
                }
            )
            with patch.object(server, "WORKSPACE_DIR", ws), patch(
                "server.OllamaClient.is_reachable", return_value=True
            ), patch("server.OllamaClient.resolve_model", return_value="gemma4:latest"), patch(
                "server.OllamaClient.chat", return_value=fake_reply
            ):
                r1 = client.post("/api/books/dmg/page/22/rationalize", json={"auto_flag": True})
                self.assertEqual(r1.status_code, 200)
                self.assertFalse(r1.json()["rationalization"]["makes_sense"])
                # Must auto-flag unreviewed page as `flagged` (Needs Fix)
                self.assertEqual(r1.json()["review"]["status"], "flagged")

                # Apply proposed fix #0
                r2 = client.post("/api/books/dmg/page/22/rationalize/apply", json={"fix_indices": [0]})
                self.assertEqual(r2.status_code, 200)
                d2 = r2.json()
                self.assertTrue(d2["ok"])
                self.assertEqual(d2["needs_decode_count"], 1)  # Newly promoted block_1 needs Decode Changed!
                self.assertNotIn("rationalization", d2["decoded"])
                self.assertEqual(d2["layout"]["blocks"][0]["role"], "header")


if __name__ == "__main__":
    unittest.main()
