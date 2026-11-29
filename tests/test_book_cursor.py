"""
Unit & regression tests for `src.book_cursor`:
  - `think: false` default, HTTP-400 think fallback, HTTP-500 retry backoff
  - `_detect_ocr_defect()` dot-leader non-false-positive (p-5 fix), prompt-echo, & under-transcription
  - Empty illustration VLM description crash guard (p-42 IndexError fix)
  - Global `pil_to_b64` hard_max_dim image safety cap
  - Piecewise `page_anchors` offset interpolation & corrupt offset guard (+34 fix)
  - Options A1 + A2: geometric indentation + dot-leader detection & section-boundary slicing
  - Option B1: recursive quadtree depth-2 subdivision + bottom-up FSM stitching
  - `polish_page_markdown()` length, numeric-fidelity, and asset-link safety guards
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from src.book_cursor import (
    BookCursor,
    DecoderConfig,
    DivideAndConquerDecoder,
    OllamaClient,
    detect_crop_indentation_profile,
    extract_inline_subtopic,
    pil_to_b64,
    polish_page_markdown,
    resolve_pdf_page_from_anchors,
    resolve_printed_page_from_anchors,
    slice_tall_prose_block,
)


class _DummyResponse:
    def __init__(self, status_code: int, payload: dict | None = None, text: str = ""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"HTTP {self.status_code}")


class TestBookCursorRegressions(unittest.TestCase):
    def test_ollama_chat_sends_think_false_and_retries_http_500(self):
        cli = OllamaClient("http://example.local:11434", timeout_s=10)
        seen_payloads = []
        responses = [
            _DummyResponse(500, text="temporary OOM"),
            _DummyResponse(200, {"message": {"content": "33", "thinking": ""}, "prompt_eval_count": 50, "eval_count": 2}),
        ]

        def fake_post(url, json=None, timeout=None):
            seen_payloads.append(dict(json))
            return responses.pop(0)

        with patch("src.book_cursor.requests.post", side_effect=fake_post), patch("time.sleep"):
            out = cli.chat("gemma4:latest", "digits only", think=False)

        self.assertEqual(out, "33")
        self.assertEqual(len(seen_payloads), 2)
        self.assertIs(seen_payloads[0]["think"], False)
        self.assertEqual(cli.stats["calls"], 1)
        self.assertEqual(cli.stats["thinking_chars"], 0)
        self.assertEqual(cli.stats["eval_tokens"], 2)

    def test_pil_to_b64_global_hard_max_dim_clamp(self):
        huge = Image.new("RGB", (2600, 3400), (255, 255, 255))
        b64 = pil_to_b64(huge, hard_max_dim=1400)
        import base64
        from io import BytesIO

        decoded = Image.open(BytesIO(base64.b64decode(b64)))
        self.assertLessEqual(max(decoded.size), 1400)

    def test_detect_ocr_defect_ignores_toc_dot_leaders_and_catches_real_bugs(self):
        """Regression for p-5 HTTP 500: dot leaders must NEVER trigger false repetition loops."""
        toc_text = "\n".join(
            [
                f"SECTION {i} " + ("." * 60) + f" {10 + i}"
                for i in range(20)
            ]
        )
        self.assertIsNone(DivideAndConquerDecoder._detect_ocr_defect(toc_text, "paragraph"))

        # Real alphanumeric repetition loop MUST still be caught
        loop_text = ("The character must roll a saving throw vs poison. " * 10).strip()
        self.assertEqual(DivideAndConquerDecoder._detect_ocr_defect(loop_text, "paragraph"), "repetition loop detected")

        # Breadcrumb prompt-echo MUST be caught (regression for old p-4..6)
        self.assertIn(
            "echoed",
            DivideAndConquerDecoder._detect_ocr_defect(
                "THE CAMPAIGN (A SAMPLE DUNGEON) > Cover",
                "paragraph",
                breadcrumb_str="THE CAMPAIGN (A SAMPLE DUNGEON) > Cover",
                highres_area=2_000_000,
            ),
        )

        # Severe under-transcription on huge block MUST be caught
        self.assertIn(
            "under-transcribed",
            DivideAndConquerDecoder._detect_ocr_defect(
                "Short line", "paragraph", highres_area=1_500_000
            ),
        )

    def test_empty_illustration_description_does_not_raise_index_error(self):
        """Regression for DMG p-42 IndexError: empty VLM description must fall back safely."""
        class EmptyVLM:
            def is_reachable(self): return True
            def resolve_model(self, p, fb): return p
            def chat(self, *args, **kwargs): return ""

        dec = DivideAndConquerDecoder(DecoderConfig(dry_run=False), client=EmptyVLM())
        dec.online = True
        with tempfile.TemporaryDirectory() as td:
            hi = Image.new("RGB", (600, 600), (255, 255, 255))
            blk = {"id": "block_28", "role": "illustration", "meta": {"highres_bbox": [50, 50, 300, 300]}}
            res = dec.decode_block(hi, blk, {"breadcrumb_str": "SPELLS"}, Path(td), "p-42")
            self.assertIn("assets/p-42_block_28.webp", res["content"])
            self.assertTrue((Path(td) / "p-42_block_28.webp").exists())

    def test_artwork_encoder_produces_non_truncated_diffusion_prompt(self):
        """Regression for truncated 120-char generic image alt text: artwork emits rich diffusion-ready spec."""
        structured_reply = json.dumps(
            {
                "title": "Three Henchmen Examining a Longsword",
                "art_style": "1979 B&W pen-and-ink line illustration with fine cross-hatching on aged matte paper.",
                "composition": "Horizontal medium shot vignette with white margins, three figures arranged left to right.",
                "subjects": "Left: a dark-skinned man in a skullcap leaning forward. Center-right: a bearded fighter holding an ornate broadsword horizontally while a robed woman beside him inspects the blade.",
                "setting_and_lighting": "Sparse tavern table interior with crisp directional ink shading and stark black-and-white contrast.",
                "text_and_signature": "none",
                "diffusion_prompt": "1979 vintage AD&D black-and-white pen-and-ink line art illustration with detailed cross-hatching, medium horizontal vignette shot of three medieval fantasy companions examining a broadsword...",
            }
        )

        class ArtVLM:
            def __init__(self, reply: str):
                self.reply = reply
                self.calls = 0

            def is_reachable(self): return True
            def resolve_model(self, p, fb): return p
            def chat(self, *args, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return json.dumps({"visual_type": "artwork", "map_style": "none", "has_numbered_rooms": False})
                return self.reply

        with tempfile.TemporaryDirectory() as td:
            hi = Image.new("RGB", (600, 600), (255, 255, 255))
            blk = {"id": "block_3", "role": "illustration", "meta": {"highres_bbox": [40, 40, 400, 260]}}
            dec = DivideAndConquerDecoder(DecoderConfig(dry_run=False), client=ArtVLM(structured_reply))
            dec.online = True
            res = dec.decode_block(hi, blk, {"breadcrumb_str": "HENCHMEN"}, Path(td), "p-37")
            self.assertTrue(res["content"].startswith("![Three Henchmen Examining a Longsword](assets/p-37_block_3.webp)"))
            self.assertIn("**Style & Medium:**", res["content"])
            self.assertIn("> **Diffusion Prompt:** 1979 vintage AD&D", res["content"])
            self.assertEqual(res["structured_visual"]["title"], "Three Henchmen Examining a Longsword")
            self.assertTrue(res["diffusion_prompt"].startswith("1979 vintage AD&D"))

            # Plain-text fallback must trim title at word boundary (never mid-word) and keep full body text
            long_plain = (
                "This black and white illustration depicts three medieval adventurers inspecting a broadsword "
                "inside a dimly lit stone chamber with intricate pen-and-ink hatching throughout the scene."
            )
            dec_fb = DivideAndConquerDecoder(DecoderConfig(dry_run=False), client=ArtVLM(long_plain))
            dec_fb.online = True
            res_fb = dec_fb.decode_block(hi, blk, {"breadcrumb_str": "HENCHMEN"}, Path(td), "p-37")
            alt_text = res_fb["content"].splitlines()[0]
            self.assertTrue(alt_text.startswith("!["))
            self.assertNotIn("resembling a st", alt_text)
            # Full plain-text description must appear below the image
            self.assertIn(long_plain, res_fb["content"])

    def test_piecewise_page_anchors_and_corrupt_offset_guard(self):
        bmap = {
            "page_offset": -1,
            "page_anchors": [
                {"pdf_page": 4, "printed_page": 3},
                {"pdf_page": 164, "printed_page": 163},
                {"pdf_page": 184, "printed_page": 184},
                {"pdf_page": 235, "printed_page": 235},
            ],
        }
        self.assertEqual(resolve_printed_page_from_anchors(35, bmap), 34)
        self.assertEqual(resolve_printed_page_from_anchors(204, bmap), 204)
        self.assertEqual(resolve_pdf_page_from_anchors(34, bmap), 35)
        self.assertEqual(resolve_pdf_page_from_anchors(204, bmap), 204)

        # Corrupt cursor_state.json page_offset (+34) must be sanitized on load
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / "book_map.json").write_text(json.dumps(bmap), encoding="utf-8")
            (out / "cursor_state.json").write_text(json.dumps({"book_id": "dmg", "page_offset": 34}), encoding="utf-8")
            cur = BookCursor("dmg", out, DivideAndConquerDecoder(DecoderConfig(dry_run=True)))
            self.assertEqual(cur.state.page_offset, -1)

    def test_inline_subtopic_extraction(self):
        self.assertEqual(extract_inline_subtopic("**Scribe:** A scribe can copy..."), "Scribe")
        self.assertEqual(extract_inline_subtopic("Steward/Castellan: Manages the keep"), "Steward/Castellan")
        self.assertEqual(extract_inline_subtopic("**Weapon Maker:** Forges arms"), "Weapon Maker")
        self.assertIsNone(extract_inline_subtopic("Note: Do not apply to undead."))
        self.assertIsNone(extract_inline_subtopic("01-15: Wandering monster appears"))

    def test_geometric_indentation_and_section_slicing(self):
        """Options A1 + A2: verify 3-level indentation, dot-leader detection, & section-aware slicing."""
        h, w = 2200, 900
        arr = np.full((h, w), 255, dtype=np.uint8)
        y = 30
        for sec in range(6):
            cv2.putText(arr, f"CHAPTER {sec}", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 20, 2)
            cv2.putText(arr, f"{10 + sec * 5}", (840, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 20, 2)
            # Draw periodic dots across baseline
            for dx in range(340, 810, 14):
                arr[y - 2 : y + 1, dx : dx + 4] = 20
            y += 45
            for sub in range(3):
                cv2.putText(arr, f"- Subsection {sub}", (75, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 20, 2)
                cv2.putText(arr, f"{11 + sec * 5 + sub}", (840, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 20, 2)
                for dx in range(340, 810, 14):
                    arr[y - 2 : y + 1, dx : dx + 4] = 20
                y += 45
                cv2.putText(arr, f"- Detail {sub}", (135, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 20, 2)
                cv2.putText(arr, f"{11 + sec * 5 + sub}", (840, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 20, 2)
                y += 45

        pil_img = Image.fromarray(arr, mode="L").convert("RGB")
        prof = detect_crop_indentation_profile(pil_img)
        self.assertTrue(prof["has_hierarchy"])
        self.assertTrue(prof["has_dot_leaders"])
        self.assertGreaterEqual(prof["max_level"], 2)

        slices = slice_tall_prose_block(pil_img, max_slice_height=900, indent_profile=prof)
        self.assertGreaterEqual(len(slices), 2)

    def test_recursive_quadtree_map_encoder_depth2_stitch(self):
        """Option B1: dense failing quadrant recurses to depth 2 and stitches cleanly."""
        class FakeClient:
            def __init__(self): self.calls = 0
            def is_reachable(self): return True
            def resolve_model(self, p, fb): return p
            def chat(self, model, prompt, **kw):
                self.calls += 1
                if "NW (Top-Left) (d=1" in prompt:
                    return json.dumps({"states": [["1","room",""],["2","room",""],["3","room",""],["4","room",""],["5","room",""]], "transitions": []})
                if "d=2" in prompt:
                    i = self.calls
                    return json.dumps({"states": [[f"Q{i}","room","door"],[f"Q{i+1}","room",""]], "transitions": [[f"Q{i}",f"Q{i+1}","E","door"]]})
                return json.dumps({"states": [["10","room","stairs"],["11","room",""]], "transitions": [["10","11","S","passage"]]})

        rng = np.random.default_rng(7)
        arr = rng.integers(0, 255, size=(1000, 1000), dtype=np.uint8)
        syn = Image.fromarray(arr, mode="L").convert("RGB")
        dec = DivideAndConquerDecoder(DecoderConfig(dry_run=True), client=FakeClient())
        sts, trs, meta, tiles_run, max_d = dec._decode_map_quadtree(
            syn, lambda lbl: f"Region: {lbl}", region_label="Dungeon", depth=1, max_depth=2
        )
        self.assertEqual(max_d, 2)
        self.assertGreaterEqual(len(sts), 6)
        self.assertGreaterEqual(len(trs), 3)

    def test_polish_page_markdown_safety_guards(self):
        class FakePolishClient:
            def __init__(self, reply): self.reply = reply
            def chat(self, *args, **kwargs): return self.reply

        raw = (
            "## HIRELINGS\n\n![Art](assets/p-35_block_1.webp)\n\n"
            "Sages and expert hirelings require substantial gold piece grants and room and board.\n\n"
            "- Scribe ........ 33\n- Spy ........ 34\n- Cost 100 g.p."
        )

        # 1. Valid polish passes all 3 guards
        good = (
            "## HIRELINGS\n\n![Art](assets/p-35_block_1.webp)\n\n"
            "Sages and expert hirelings require substantial gold piece grants and room and board.\n\n"
            "- Scribe — p. 33\n- Spy — p. 34\n- Cost 100 g.p."
        )
        res_ok = polish_page_markdown(raw, {"printed_page": 34}, FakePolishClient(good))
        self.assertTrue(res_ok["ok"])
        self.assertEqual(res_ok["stats"]["numeric_fidelity"], 1.0)

        # 2. Missing asset link is rejected
        bad_asset = (
            "## HIRELINGS\n\n"
            "Sages and expert hirelings require substantial gold piece grants and room and board.\n\n"
            "- Scribe — p. 33\n- Spy — p. 34\n- Cost 100 g.p."
        )
        res_bad_asset = polish_page_markdown(raw, {"printed_page": 34}, FakePolishClient(bad_asset))
        self.assertFalse(res_bad_asset["ok"])
        self.assertIn("Asset", res_bad_asset["reason"])

        # 3. Dropped numbers are rejected
        bad_nums = (
            "## HIRELINGS\n\n![Art](assets/p-35_block_1.webp)\n\n"
            "Sages and expert hirelings require substantial gold piece grants and room and board.\n\n"
            "- Scribe — p. 99\n- Spy — p. 98\n- Cost 999 g.p."
        )
        res_bad_nums = polish_page_markdown(raw, {"printed_page": 34}, FakePolishClient(bad_nums))
        self.assertFalse(res_bad_nums["ok"])
        self.assertIn("Numeric fidelity", res_bad_nums["reason"])

        # 4. Truncation is rejected
        res_trunc = polish_page_markdown(raw, {"printed_page": 34}, FakePolishClient("Short"))
        self.assertFalse(res_trunc["ok"])
        self.assertIn("Length safety guard", res_trunc["reason"])


if __name__ == "__main__":
    unittest.main()
