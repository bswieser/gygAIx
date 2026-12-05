"""
FastAPI endpoint & concurrency lock regression tests for `server.py`.
Runs cleanly against an isolated temporary workspace directory so real book workspaces are untouched.
"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import server


class TestStudioServerAPI(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.ws = self.tmp / "workspace"
        self.ws.mkdir(parents=True, exist_ok=True)
        self.client = TestClient(server.app)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_review_status_corpus_refs_and_polish_revert(self):
        with patch.object(server, "WORKSPACE_DIR", self.ws):
            # Seed a fake reference book (`dmg`) with glossary & map
            dmg_dir = self.ws / "dmg"
            dmg_dir.mkdir(parents=True, exist_ok=True)
            (dmg_dir / "glossary.json").write_text(json.dumps({"A.C.": "Armor Class", "g.p.": "Gold Pieces"}), encoding="utf-8")
            (dmg_dir / "book_map.json").write_text(
                json.dumps({"chapters": [{"title": "COMBAT"}], "index_metanyms": {"Castle": ["Fortress"]}}),
                encoding="utf-8",
            )

            # 1. Corpus API lists `dmg` as available reference corpus for new book `ph`
            r1 = self.client.get("/api/books/ph/corpus")
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()
            self.assertFalse(d1["configured"])
            self.assertEqual(d1["available_books"][0]["book_id"], "dmg")

            # 2. Save corpus selection
            r2 = self.client.put("/api/books/ph/corpus", json={"reference_books": ["dmg"], "configured": True})
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["reference_books"], ["dmg"])

            # 3. 1-click Review status endpoint persists cleanly
            r3 = self.client.put("/api/books/ph/page/12/review", json={"status": "verified", "note": "Looks great"})
            self.assertEqual(r3.status_code, 200)
            self.assertEqual(r3.json()["review"]["status"], "verified")

            # 4. Save Edits with UNCHANGED block text MUST preserve polished_markdown!
            ph_dec = self.ws / "ph" / "pages_decoded"
            ph_dec.mkdir(parents=True, exist_ok=True)
            (ph_dec / "decoded_p-12.json").write_text(
                json.dumps(
                    {
                        "page_id": "p-12",
                        "pdf_page": 12,
                        "printed_page": 11,
                        "running_headers": ["CLASSES"],
                        "polished_markdown": "## POLISHED VERSION",
                        "blocks": [{"id": "p-12:block_1", "role": "paragraph", "content": "Raw block text."}],
                    }
                ),
                encoding="utf-8",
            )
            r_save_noop = self.client.put(
                "/api/books/ph/page/12/content",
                json={
                    "blocks": [{"id": "p-12:block_1", "content": "Raw block text."}],
                    "printed_page": 11,
                    "review_status": "verified",
                },
            )
            self.assertEqual(r_save_noop.status_code, 200)
            self.assertEqual(r_save_noop.json()["markdown"], "## POLISHED VERSION")

            # 5. Polish revert (`DELETE /polish`) cleanly removes polished_markdown & returns raw MD
            r4 = self.client.delete("/api/books/ph/page/12/polish")
            self.assertEqual(r4.status_code, 200)
            self.assertIn("Raw block text.", r4.json()["markdown"])
            self.assertNotIn("polished_markdown", r4.json()["decoded"])

    def test_per_page_lock_serializes_concurrent_writes(self):
        lk1 = server.get_page_lock("dmg", 15)
        lk2 = server.get_page_lock("DMG", 15)
        lk3 = server.get_page_lock("dmg", 16)
        self.assertIs(lk1, lk2)
        self.assertIsNot(lk1, lk3)

        events: list[str] = []
        started = threading.Event()

        def worker_a():
            with server.get_page_lock("dmg", 99):
                events.append("a_in")
                started.set()
                import time
                time.sleep(0.05)
                events.append("a_out")

        def worker_b():
            started.wait()
            with server.get_page_lock("dmg", 99):
                events.append("b_in")
                events.append("b_out")

        ta = threading.Thread(target=worker_a)
        tb = threading.Thread(target=worker_b)
        ta.start()
        tb.start()
        ta.join()
        tb.join()
        self.assertEqual(events, ["a_in", "a_out", "b_in", "b_out"])

    def test_recreate_prompt_mod_and_image_backends(self):
        import base64
        import io
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            dec_dir = ws / "ph" / "pages_decoded"
            dec_dir.mkdir(parents=True, exist_ok=True)
            (dec_dir / "decoded_p-12.json").write_text(
                json.dumps(
                    {
                        "page_id": "p-12",
                        "pdf_page": 12,
                        "printed_page": 11,
                        "blocks": [
                            {
                                "id": "p-12:block_3",
                                "role": "illustration",
                                "asset_path": "assets/p-12_block_3.webp",
                                "diffusion_prompt": "1979 B&W pen-and-ink line art of three medieval adventurers inspecting a broadsword.",
                                "content": "![Three Adventurers](assets/p-12_block_3.webp)\n\n> **Diffusion Prompt:** 1979 B&W pen-and-ink line art of three medieval adventurers inspecting a broadsword.",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            buf = io.BytesIO()
            Image.new("RGB", (64, 64), (120, 40, 30)).save(buf, format="PNG")
            fake_png = buf.getvalue()
            fake_b64 = base64.b64encode(fake_png).decode("ascii")

            class _Resp:
                def __init__(self, code, payload):
                    self.status_code = code
                    self._p = payload
                    self.text = json.dumps(payload)

                def json(self):
                    return self._p

            with patch.object(server, "WORKSPACE_DIR", ws):
                # 1. Presets endpoint
                rp = self.client.get("/api/recreate/presets")
                self.assertEqual(rp.status_code, 200)
                self.assertGreaterEqual(len(rp.json()["presets"]), 4)

                # 2. Prompt Mod endpoint (mocked LLM rewrite)
                with patch("server.OllamaClient.is_reachable", return_value=True), patch(
                    "server.OllamaClient.chat",
                    return_value="Photorealistic 35mm film still of three medieval adventurers inspecting a weathered steel broadsword.",
                ):
                    rm = self.client.post(
                        "/api/books/ph/page/12/recreate/modify-prompt",
                        json={"block_id": "p-12:block_3", "modification": "line art -> photorealistic"},
                    )
                self.assertEqual(rm.status_code, 200)
                self.assertIn("Photorealistic 35mm", rm.json()["modified_prompt"])

                # 3. Successful image generation via OpenAI-compatible backend saves & serves PNG
                with patch(
                    "src.image_recreator.requests.post",
                    return_value=_Resp(200, {"data": [{"b64_json": fake_b64}]}),
                ):
                    rg = self.client.post(
                        "/api/books/ph/page/12/recreate",
                        json={
                            "block_id": "p-12:block_3",
                            "mode": "verbatim",
                            "backend": "openai",
                            "image_url": "http://192.168.0.9:8080",
                            "image_model": "flux2-klein",
                            "width": 512,
                            "height": 512,
                        },
                    )
                self.assertEqual(rg.status_code, 200)
                body = rg.json()
                self.assertTrue(body["ok"])
                r_img = self.client.get(body["image_url"])
                self.assertEqual(r_img.status_code, 200)
                self.assertEqual(r_img.headers["content-type"], "image/png")

                # 4. Ollama 0.40 unsupported error returns actionable hint without losing prompt
                with patch(
                    "src.image_recreator.requests.post",
                    return_value=_Resp(400, {"error": "image generation models are not currently supported"}),
                ):
                    ro = self.client.post(
                        "/api/books/ph/page/12/recreate",
                        json={
                            "block_id": "p-12:block_3",
                            "mode": "verbatim",
                            "backend": "ollama",
                            "image_url": "http://192.168.0.9:11434",
                            "image_model": "x/flux2-klein:latest",
                        },
                    )
                self.assertEqual(ro.status_code, 200)
                self.assertFalse(ro.json()["ok"])
                self.assertIn("not currently supported", ro.json()["error"])
                self.assertIn("ComfyUI", ro.json()["hint"])
                self.assertIn("broadsword", ro.json()["prompt_used"])

    def test_atomic_review_state_no_concurrent_json_decode_error(self):
        """Regression for p-180 concurrent save_review_state + load_review_state JSONDecodeError."""
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            errors: list[Exception] = []
            with patch.object(server, "WORKSPACE_DIR", ws):
                server.save_review_state("dmg", {"p-1": {"status": "verified"}})

                def writer():
                    for i in range(40):
                        try:
                            server.save_review_state("dmg", {f"p-{i}": {"status": "verified", "note": "ok" * 20}})
                        except Exception as e:
                            errors.append(e)

                def reader():
                    for _ in range(80):
                        try:
                            d = server.load_review_state("dmg")
                            self.assertIsInstance(d, dict)
                        except Exception as e:
                            errors.append(e)

                tw = threading.Thread(target=writer)
                tr = threading.Thread(target=reader)
                tw.start()
                tr.start()
                tw.join()
                tr.join()
            self.assertEqual(errors, [])

    def test_ambient_layout_worker_yields_when_busy_and_skips_existing(self):
        """Ambient background layout worker yields when busy/paused and lays out only missing RAW pages."""
        with tempfile.TemporaryDirectory() as td:
            books = Path(td) / "books"
            ws = Path(td) / "workspace"
            books.mkdir()
            (books / "dmg.pdf").write_bytes(b"%PDF-1.4")
            layouts_dir = ws / "dmg" / "layouts"
            layouts_dir.mkdir(parents=True, exist_ok=True)
            # Pre-existing human-edited p-1 layout must NEVER be touched
            (layouts_dir / "layout_p-1.json").write_text(json.dumps({"human": True}), encoding="utf-8")

            worker = server.AmbientLayoutWorker(idle_grace_s=1.5, poll_interval_s=0.1)
            called_pages: list[int] = []

            def fake_ensure_layout(bid, pnum, force=False, **kw):
                called_pages.append(pnum)
                (layouts_dir / f"layout_p-{pnum}.json").write_text(json.dumps({"page": pnum}), encoding="utf-8")
                return {"page": pnum}

            with patch.object(server, "BOOKS_DIR", books), patch.object(server, "WORKSPACE_DIR", ws), patch.object(
                server, "get_book_page_count", return_value=3
            ), patch.object(server, "ensure_page_layout", side_effect=fake_ensure_layout):
                # 1. Yields when interactive activity just occurred
                worker.note_activity("dmg")
                self.assertFalse(worker.step_once())
                self.assertEqual(worker.snapshot()["state"], "yielding")
                self.assertEqual(called_pages, [])

                # 2. Yields when paused via toggle
                worker.last_activity_ts = 0.0
                worker.set_enabled(False)
                self.assertFalse(worker.step_once())
                self.assertEqual(worker.snapshot()["state"], "paused")

                # 3. Re-enabled & idle -> processes p-2, then p-3, then goes idle (skipping p-1!)
                worker.set_enabled(True)
                self.assertTrue(worker.step_once())
                self.assertTrue(worker.step_once())
                self.assertFalse(worker.step_once())
                self.assertEqual(called_pages, [2, 3])
                self.assertEqual(worker.snapshot()["state"], "idle")
                self.assertEqual(worker.snapshot()["processed_session"], 2)
                self.assertEqual(json.loads((layouts_dir / "layout_p-1.json").read_text())["human"], True)

        # Toggle endpoint smoke check
        rt1 = self.client.post("/api/ambient/toggle", json={"enabled": False})
        self.assertEqual(rt1.status_code, 200)
        self.assertFalse(rt1.json()["ambient"]["enabled"])
        rt2 = self.client.post("/api/ambient/toggle", json={"enabled": True})
        self.assertEqual(rt2.status_code, 200)
        self.assertTrue(rt2.json()["ambient"]["enabled"])

    def test_approve_select_and_delete_asset_variants(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            dec_dir = ws / "dmg" / "pages_decoded"
            assets_dir = ws / "dmg" / "assets"
            rec_dir = ws / "dmg" / "recreations"
            for d in (dec_dir, assets_dir, rec_dir):
                d.mkdir(parents=True, exist_ok=True)

            Image.new("RGB", (64, 64), (220, 220, 220)).save(assets_dir / "p-37_block_3.webp", format="WEBP")
            Image.new("RGB", (64, 64), (40, 80, 120)).save(rec_dir / "p-37_block_3_12345.png", format="PNG")
            (rec_dir / "p-37_block_3_12345.json").write_text(
                json.dumps({"modification": "photorealistic", "meta": {"model": "flux2", "seed": 42}}),
                encoding="utf-8",
            )
            (dec_dir / "decoded_p-37.json").write_text(
                json.dumps(
                    {
                        "page_id": "p-37",
                        "pdf_page": 37,
                        "printed_page": 36,
                        "polished_markdown": "## HENCHMEN\n\n![Art](assets/p-37_block_3.webp)\n\nText.",
                        "blocks": [
                            {
                                "id": "p-37:block_3",
                                "role": "illustration",
                                "asset_path": "assets/p-37_block_3.webp",
                                "content": "![Art](assets/p-37_block_3.webp)\n\n> **Diffusion Prompt:** test",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with patch.object(server, "WORKSPACE_DIR", ws):
                # 1. Approve recreation as active alternate
                ra = self.client.post(
                    "/api/books/dmg/page/37/assets/approve",
                    json={
                        "block_id": "p-37:block_3",
                        "recreation_filename": "p-37_block_3_12345.png",
                        "label": "Photorealistic",
                        "set_active": True,
                    },
                )
                self.assertEqual(ra.status_code, 200)
                body = ra.json()
                alt_id = body["variant"]["id"]
                alt_path = body["variant"]["path"]
                self.assertTrue((assets_dir / Path(alt_path).name).exists())
                self.assertIn(alt_path, body["markdown"])
                blk = body["decoded"]["blocks"][0]
                self.assertEqual(blk["active_asset_id"], alt_id)
                self.assertEqual(len(blk["asset_variants"]), 2)

                # 2. Switch back to original scan
                rs = self.client.put(
                    "/api/books/dmg/page/37/assets/select",
                    json={"block_id": "p-37:block_3", "variant_id": "original"},
                )
                self.assertEqual(rs.status_code, 200)
                self.assertIn("assets/p-37_block_3.webp", rs.json()["markdown"])

                # 3. Cannot delete original; deleting alternate succeeds cleanly
                r_bad = self.client.request(
                    "DELETE",
                    "/api/books/dmg/page/37/assets/variant",
                    json={"block_id": "p-37:block_3", "variant_id": "original"},
                )
                self.assertEqual(r_bad.status_code, 400)
                r_del = self.client.request(
                    "DELETE",
                    "/api/books/dmg/page/37/assets/variant",
                    json={"block_id": "p-37:block_3", "variant_id": alt_id},
                )
                self.assertEqual(r_del.status_code, 200)
                self.assertEqual(len(r_del.json()["decoded"]["blocks"][0]["asset_variants"]), 1)

    def test_hybrid_map_grid_extractor_and_test_redraw_endpoint(self):
        import numpy as np
        from PIL import Image
        from src.map_grid_extractor import (
            decompress_rects_to_grid,
            enrich_map_spec_with_grid,
            extract_graph_paper_grid,
            render_map_spec_svg,
        )

        # Build crisp synthetic 12x10 dark-rock / white-floor graph-paper dungeon (cell=30px)
        cell = 30
        pad = 60
        W, H = 12 * cell + pad * 2, 10 * cell + pad * 2
        arr = np.full((H, W), 45, dtype=np.uint8)
        gt = np.zeros((10, 12), dtype=np.uint8)
        gt[1:4, 1:5] = 1   # Room 1: 4x3
        gt[2, 5:8] = 1     # Corridor: 3x1
        gt[1:5, 8:11] = 1  # Room 2: 3x4
        for r in range(10):
            for c in range(12):
                if gt[r, c]:
                    y1, y2 = pad + r * cell, pad + (r + 1) * cell
                    x1, x2 = pad + c * cell, pad + (c + 1) * cell
                    arr[y1 + 1 : y2, x1 + 1 : x2] = 248
        syn_im = Image.fromarray(arr, mode="L").convert("RGB")

        ginfo = extract_graph_paper_grid(syn_im)
        self.assertTrue(ginfo["grid_detected"])
        self.assertEqual(ginfo["cols"], 10)  # trimmed cols 1..10
        self.assertEqual(ginfo["rows"], 4)   # trimmed rows 1..4
        reconstructed = decompress_rects_to_grid(ginfo["cols"], ginfo["rows"], ginfo["floor_rects"])
        self.assertTrue(np.array_equal(reconstructed, gt[1:5, 1:11]))

        enriched = enrich_map_spec_with_grid(
            {
                "grid_scale": "1 sq = 10 ft",
                "states": [
                    {"id": "1", "kind": "room", "bbox_cells": [0, 0, 4, 3], "features": ["door"]},
                    {"id": "2", "kind": "room", "bbox_cells": [7, 0, 3, 4], "features": ["stairs"]},
                ],
                "transitions": [{"from": "1", "to": "2", "direction": "E", "via": "passage"}],
                "portals": [{"type": "door", "cell": [4, 1], "connects": "1-2"}],
            },
            ginfo,
        )
        self.assertEqual(enriched["states"][0]["dims_ft"], "40x30 ft")
        self.assertEqual(enriched["states"][0]["area_ft2"], 1200)
        self.assertGreater(enriched["transitions"][0]["distance_ft"], 0)
        svg = render_map_spec_svg(enriched, show_fsm=True)
        self.assertIn("<svg", svg)
        self.assertIn("Pure-Spec Redraw", svg)

        # Also test `/api/books/{id}/page/{p}/map-redraw` endpoint
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            dec_dir = ws / "dmg" / "pages_decoded"
            dec_dir.mkdir(parents=True, exist_ok=True)
            (dec_dir / "decoded_p-96.json").write_text(
                json.dumps(
                    {
                        "page_id": "p-96",
                        "pdf_page": 96,
                        "blocks": [
                            {
                                "id": "p-96:block_3",
                                "role": "map",
                                "asset_path": "assets/p-96_block_3.webp",
                                "structured_visual": enriched,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with patch.object(server, "WORKSPACE_DIR", ws):
                r = self.client.get("/api/books/dmg/page/96/map-redraw?block_id=p-96:block_3&show_fsm=true")
                self.assertEqual(r.status_code, 200)
                d = r.json()
                self.assertTrue(d["ok"])
                self.assertTrue(d["stats"]["grid_detected"])
                self.assertIn("<svg", d["svg"])

    def test_incremental_decode_only_changed_blocks(self):
        """Regression for p-22 workflow: Decode Changed re-OCRs only new/moved/role-changed blocks."""
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            lay_dir = ws / "dmg" / "layouts"
            dec_dir = ws / "dmg" / "pages_decoded"
            pages_dir = ws / "dmg" / "pages"
            for d in (lay_dir, dec_dir, pages_dir):
                d.mkdir(parents=True, exist_ok=True)
            hi_path = pages_dir / "p-22.png"
            Image.new("RGB", (800, 1000), (255, 255, 255)).save(hi_path)

            layout = {
                "page_metadata": {
                    "page_id": "p-22",
                    "source_width": 800,
                    "source_height": 1000,
                    "highres_width": 800,
                    "highres_height": 1000,
                    "work_width": 800,
                    "work_height": 1000,
                    "highres_path": str(hi_path),
                    "body_rotation_deg": 0,
                    "total_blocks": 3,
                    "total_reading_blocks": 3,
                },
                "blocks": [
                    {"id": "block_1", "role": "paragraph", "bbox": [10, 10, 300, 100], "reading_order": 1, "orientation_deg": 0, "meta": {"highres_bbox": [10, 10, 300, 100]}},
                    {"id": "block_2", "role": "paragraph", "bbox": [10, 120, 350, 220], "reading_order": 2, "orientation_deg": 0, "meta": {"highres_bbox": [10, 120, 350, 220]}},
                    {"id": "block_new", "role": "header", "bbox": [400, 10, 700, 50], "reading_order": 3, "orientation_deg": 0, "meta": {"highres_bbox": [400, 10, 700, 50]}},
                ],
            }
            (lay_dir / "layout_p-22.json").write_text(json.dumps(layout), encoding="utf-8")
            (dec_dir / "decoded_p-22.json").write_text(
                json.dumps(
                    {
                        "page_id": "p-22",
                        "pdf_page": 22,
                        "printed_page": 21,
                        "running_headers": ["SPELLS"],
                        "blocks": [
                            {"id": "p-22:block_1", "role": "paragraph", "reading_order": 1, "bbox": [10, 10, 300, 100], "highres_bbox": [10, 10, 300, 100], "orientation_deg": 0, "content": "Unchanged block 1 text."},
                            {"id": "p-22:block_2", "role": "paragraph", "reading_order": 2, "bbox": [10, 120, 300, 200], "highres_bbox": [10, 120, 300, 200], "orientation_deg": 0, "content": "Old cropped block 2."},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            decoded_ids: list[str] = []

            class FakeDecoder:
                def __init__(self, cfg):
                    self.online = True
                def decode_block(self, hi_img, blk, hints, assets_dir, pid):
                    decoded_ids.append(blk["id"])
                    return {"content": f"FRESH {blk['id']}", "self_corrected": False}

            with patch.object(server, "WORKSPACE_DIR", ws), patch.object(server, "DivideAndConquerDecoder", FakeDecoder):
                r = self.client.post("/api/books/dmg/page/22/decode", json={"only_changed": True})
                self.assertEqual(r.status_code, 200)
                body = r.json()
                self.assertEqual(body["decoded_count"], 2)
                self.assertEqual(body["skipped_count"], 1)
                self.assertEqual(decoded_ids, ["block_2", "block_new"])
                contents = [b["content"] for b in body["decoded"]["blocks"]]
                self.assertEqual(contents, ["Unchanged block 1 text.", "FRESH block_2", "FRESH block_new"])

                # Second call with no further edits must skip ALL 3 blocks!
                decoded_ids.clear()
                r2 = self.client.post("/api/books/dmg/page/22/decode", json={"only_changed": True})
                self.assertEqual(r2.json()["decoded_count"], 0)
                self.assertEqual(r2.json()["skipped_count"], 3)
                self.assertEqual(decoded_ids, [])

    def test_save_layout_single_role_change_does_not_flag_untouched_blocks_from_highres_rounding(self):
        """
        Regression test for DMG p-19 bug: changing 1 block's role when OpenCV's `highres_bbox`
        differs by 1-3px from `bbox * (highres_width / source_width)` must ONLY flag that
        1 changed block as `needs_reocr`, NEVER the untouched blocks!
        """
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            bdir = ws / "dmg"
            (bdir / "layouts").mkdir(parents=True)
            (bdir / "pages_decoded").mkdir(parents=True)
            # Deliberately give OpenCV highres_bbox a 2px offset vs naive `bbox * (2381/758)`
            orig_hi_1 = [33, 143, 535, 175]
            orig_hi_2 = [33, 222, 535, 315]
            layout_doc = {
                "page_metadata": {
                    "page_id": "p-19",
                    "source_width": 758,
                    "source_height": 1024,
                    "highres_width": 2381,
                    "highres_height": 3216,
                    "work_width": 800,
                    "work_height": 1081,
                    "body_rotation_deg": 0,
                },
                "blocks": [
                    {"id": "block_1", "role": "paragraph", "reading_order": 1, "bbox": [10, 45, 170, 55], "meta": {"highres_bbox": orig_hi_1}},
                    {"id": "block_2", "role": "paragraph", "reading_order": 2, "bbox": [10, 70, 170, 100], "meta": {"highres_bbox": orig_hi_2}},
                ],
            }
            dec_doc = {
                "page_id": "p-19",
                "pdf_page": 19,
                "printed_page": 18,
                "blocks": [
                    {"id": "p-19:block_1", "role": "paragraph", "reading_order": 1, "bbox": [10, 45, 170, 55], "highres_bbox": orig_hi_1, "content": "Untouched paragraph.", "needs_reocr": False},
                    {"id": "p-19:block_2", "role": "paragraph", "reading_order": 2, "bbox": [10, 70, 170, 100], "highres_bbox": orig_hi_2, "content": "Will become list.", "needs_reocr": False},
                ],
            }
            (bdir / "layouts" / "layout_p-19.json").write_text(json.dumps(layout_doc), encoding="utf-8")
            (bdir / "pages_decoded" / "decoded_p-19.json").write_text(json.dumps(dec_doc), encoding="utf-8")

            with patch.object(server, "WORKSPACE_DIR", ws):
                # Change ONLY block_2 role: paragraph -> list
                r = self.client.put(
                    "/api/books/dmg/page/19/layout",
                    json={
                        "blocks": [
                            {"id": "block_1", "role": "paragraph", "reading_order": 1, "bbox": [10, 45, 170, 55]},
                            {"id": "block_2", "role": "list", "reading_order": 2, "bbox": [10, 70, 170, 100]},
                        ]
                    },
                )
                self.assertEqual(r.status_code, 200)
                saved_dec = json.loads((bdir / "pages_decoded" / "decoded_p-19.json").read_text(encoding="utf-8"))
                blks = {b["id"]: b for b in saved_dec["blocks"]}
                self.assertFalse(blks["p-19:block_1"]["needs_reocr"])  # Untouched block stays clean!
                self.assertTrue(blks["p-19:block_2"]["needs_reocr"])   # Only the retagged block flagged!

                # Dismiss re-OCR for block_2 (keeping its new `list` role & existing text!)
                rc = self.client.post(
                    "/api/books/dmg/page/19/clear-reocr",
                    json={"block_ids": ["block_2"]},
                )
                self.assertEqual(rc.status_code, 200)
                self.assertEqual(rc.json()["cleared_count"], 1)
                after = {b["id"]: b for b in rc.json()["decoded"]["blocks"]}
                self.assertFalse(after["p-19:block_2"]["needs_reocr"])
                self.assertEqual(after["p-19:block_2"]["role"], "list")
                self.assertEqual(after["p-19:block_2"]["content"], "Will become list.")
                self.assertFalse(rc.json()["decoded"]["layout_dirty"])


if __name__ == "__main__":
    unittest.main()
