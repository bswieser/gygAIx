import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import server
from src.book_cursor import OllamaClient, coalesce_prose_blocks_for_ocr
from src.book_summarizer import build_library_catalog, build_summary_graph_nodes_and_edges, summarize_book_package
from src.qa_agents import (
    audit_book_continuity,
    audit_page_deterministic,
    clear_infra_false_flags,
    heal_page_autonomous,
)
from src.semantic_index import Embedder768, RulesKnowledgeBase


class TestQAAndPerformanceUpgrades(unittest.TestCase):
    def test_p0_rebuild_preserves_summary_nodes_and_catalog_scans_layouts_dir(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            kn = Path(td) / "knowledge"
            # Book with only `layouts/` (like PHB/MM/B4/S1 laid out by Ambient Worker)
            (ws / "mm" / "layouts").mkdir(parents=True)
            (ws / "mm" / "layouts" / "layout_p-1.json").write_text("{}", encoding="utf-8")
            cat = build_library_catalog(ws, kn)
            self.assertEqual(cat["total_books"], 1)
            self.assertEqual(cat["books"][0]["book_id"], "mm")
            self.assertEqual(cat["books"][0]["book_role"], "bestiary")

            # Verify index_book preserves Stage 3 summary nodes on rebuild!
            kb = RulesKnowledgeBase(kn / "dnd_rules.db", embedder=Embedder768(dry_run=True))
            book_json = {
                "book_id": "dmg",
                "pages": [
                    {
                        "page_id": "p-34",
                        "pdf_page": 34,
                        "printed_page": 33,
                        "running_headers": ["HIRELINGS"],
                        "blocks": [{"id": "p-34:b1", "role": "paragraph", "content": "Sages charge gold pieces per day."}],
                    }
                ],
            }
            kb.index_book(book_json, {"Sage": "Expert scholar"})
            kb.upsert_summary_nodes(
                "dmg",
                [
                    {
                        "id": "dmg:book_summary",
                        "book_id": "dmg",
                        "node_type": "book_summary",
                        "title": "DMG Book Brief",
                        "breadcrumb": ["DMG"],
                        "pages": [],
                        "categories": ["core_rules"],
                        "themes": [],
                        "metanyms": [],
                        "intent": "Executive brief",
                        "content_markdown": "Core Dungeon Masters Guide.",
                        "structured_data": {"level": 3},
                        "citation": {"book_id": "dmg"},
                    }
                ],
                [],
            )
            # Re-run index_book (simulating Rebuild Index) -> summary node MUST survive!
            kb.index_book(book_json, {"Sage": "Expert scholar"})
            detail = kb.get_node_detail("dmg:book_summary")
            self.assertIsNotNone(detail)
            self.assertEqual(detail["node_type"], "book_summary")

    def test_p1_batched_embed_endpoint_and_vector_cache_invalidation(self):
        client = OllamaClient("http://127.0.0.1:11434")
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {"embeddings": [[0.1] * 768, [0.2] * 768, [0.3] * 768]}

        with patch("src.book_cursor.requests.post", return_value=fake_resp) as mock_post:
            vecs = client.embed_batch(["a", "b", "c"], batch_size=32)
            self.assertEqual(len(vecs), 3)
            # Single batched HTTP call to `/api/embed` instead of 3 separate calls!
            self.assertEqual(mock_post.call_count, 1)
            self.assertTrue(mock_post.call_args[0][0].endswith("/api/embed"))

        # Verify in-memory vector cache serves searches and invalidates cleanly on write
        with tempfile.TemporaryDirectory() as td:
            kb = RulesKnowledgeBase(Path(td) / "test.db", embedder=Embedder768(dry_run=True))
            kb.index_book(
                {
                    "book_id": "dmg",
                    "pages": [
                        {
                            "page_id": "p-1",
                            "pdf_page": 1,
                            "printed_page": 1,
                            "running_headers": ["COMBAT"],
                            "blocks": [{"id": "p-1:b1", "role": "paragraph", "content": "Initiative determines who attacks first."}],
                        }
                    ],
                },
                {},
            )
            h1 = kb.search_rules("initiative attacks first", mode="fast", top_k=3)
            self.assertTrue(h1)
            self.assertIn("Initiative", h1[0]["content_markdown"])

            # Update DB with new book content -> cache must invalidate and return new rule!
            kb.index_book(
                {
                    "book_id": "dmg",
                    "pages": [
                        {
                            "page_id": "p-2",
                            "pdf_page": 2,
                            "printed_page": 2,
                            "running_headers": ["TREASURE"],
                            "blocks": [{"id": "p-2:b1", "role": "paragraph", "content": "Vorpal sword severs heads on natural twenty."}],
                        }
                    ],
                },
                {},
            )
            h2 = kb.search_rules("vorpal sword severs heads", mode="fast", top_k=3)
            self.assertTrue(h2)
            self.assertIn("Vorpal", h2[0]["content_markdown"])

    def test_p2_column_strip_coalescing_reduces_fragments_without_touching_tables(self):
        # 5 stacked blocks in Col 1 (3 prose/headers + 1 table + 1 prose) + 2 prose in Col 2
        def mk(bid, role, bbox, order):
            return {
                "id": bid,
                "role": role,
                "reading_order": order,
                "bbox": bbox,
                "orientation_deg": 0,
                "meta": {"highres_bbox": [c * 3 for c in bbox]},
            }

        blocks = [
            mk("b1", "header", [20, 40, 280, 70], 1),
            mk("b2", "paragraph", [20, 78, 280, 150], 2),
            mk("b3", "paragraph", [20, 158, 280, 230], 3),
            mk("b4", "table", [20, 245, 280, 380], 4),
            mk("b5", "paragraph", [20, 395, 280, 470], 5),
            mk("b6", "paragraph", [320, 40, 580, 140], 6),
            mk("b7", "paragraph", [320, 150, 580, 250], 7),
        ]
        merged = coalesce_prose_blocks_for_ocr(blocks, max_highres_h=1150, max_gap_px=46)
        # b1+b2+b3 -> 1 strip; b4 (table) untouched; b5 -> 1; b6+b7 -> 1 strip => 7 blocks -> 4 calls!
        self.assertEqual(len(merged), 4)
        self.assertEqual(merged[0]["merged_block_ids"], ["b1", "b2", "b3"])
        self.assertEqual(merged[1]["role"], "table")
        self.assertEqual(merged[1]["id"], "b4")
        self.assertEqual(merged[3]["merged_block_ids"], ["b6", "b7"])

    def test_p3_p4_gatekeeper_self_healer_human_lock_and_watchdog(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "dmg"
            (root / "pages_decoded").mkdir(parents=True)
            (root / "layouts").mkdir(parents=True)

            # Page 15: prose misclassified as table + duplicated running header + empty caption
            p15_doc = {
                "page_id": "p-15",
                "pdf_page": 15,
                "printed_page": 14,
                "running_headers": ["DISEASE AND DEATH"],
                "blocks": [
                    {
                        "id": "p-15:b1",
                        "role": "table",
                        "content": "A severe malady will lower the character's hit points and prevent normal combat activity.",
                    },
                    {
                        "id": "p-15:b2",
                        "role": "paragraph",
                        "content": "DISEASE AND DEATH\nCharacters afflicted by plague must rest for two weeks.",
                    },
                    {
                        "id": "p-15:b3",
                        "role": "caption",
                        "content": "",
                    },
                ],
            }
            p15_lay = {
                "page_metadata": {"source_width": 600, "source_height": 800, "highres_path": ""},
                "blocks": [
                    {"id": "b1", "role": "table", "bbox": [10, 10, 200, 100], "meta": {"highres_bbox": [30, 30, 600, 300]}},
                    {"id": "b2", "role": "paragraph", "bbox": [10, 110, 200, 200], "meta": {"highres_bbox": [30, 330, 600, 600]}},
                    {"id": "b3", "role": "caption", "bbox": [10, 210, 200, 230], "meta": {"highres_bbox": [30, 630, 600, 690]}},
                ],
            }
            (root / "pages_decoded" / "decoded_p-15.json").write_text(json.dumps(p15_doc), encoding="utf-8")
            (root / "layouts" / "layout_p-15.json").write_text(json.dumps(p15_lay), encoding="utf-8")

            # Page 16: human-verified page -> Self-Healer MUST NOT touch it!
            p16_doc = {
                "page_id": "p-16",
                "pdf_page": 16,
                "printed_page": 15,
                "running_headers": ["DISEASE AND DEATH"],
                "blocks": [{"id": "p-16:b1", "role": "table", "content": "Human approved prose in table slot."}],
            }
            (root / "pages_decoded" / "decoded_p-16.json").write_text(json.dumps(p16_doc), encoding="utf-8")

            # Agent 1 catches all 3 defects on p-15
            aud = audit_page_deterministic(p15_doc, p15_lay, book_root=root)
            codes = {i["code"] for i in aud["issues"]}
            self.assertIn("prose_tagged_as_table", codes)
            self.assertIn("running_header_duplicated_in_body", codes)
            self.assertIn("empty_block_content", codes)

            # Agent 2 heals p-15 autonomously with 0 VLM calls and writes undo snapshot
            h15 = heal_page_autonomous("dmg", root, 15, allow_vlm=False)
            self.assertTrue(h15["healed"])
            self.assertEqual(h15["recommended_status"], "auto_verified")
            self.assertTrue(Path(h15["backup_path"]).exists())
            reloaded = json.loads((root / "pages_decoded" / "decoded_p-15.json").read_text(encoding="utf-8"))
            self.assertEqual(len(reloaded["blocks"]), 2)
            self.assertEqual(reloaded["blocks"][0]["role"], "paragraph")
            self.assertFalse(reloaded["blocks"][1]["content"].startswith("DISEASE AND DEATH"))

            # Agent 2 respects human-verified lock on p-16
            h16 = heal_page_autonomous("dmg", root, 16, review_entry={"status": "verified"}, allow_vlm=False)
            self.assertEqual(h16["reason"], "human_protected")

            # Clear false infra-outage flags cleanly
            rstate = {
                "p-159": {"status": "flagged", "note": "Auto-error: HTTPConnectionPool(host='192.168.0.9'): Max retries exceeded"},
                "p-22": {"status": "flagged", "note": "Human note: check map"},
            }
            cleaned, cleared = clear_infra_false_flags(rstate)
            self.assertEqual(cleared, ["p-159"])
            self.assertIn("p-22", cleaned)
            self.assertNotIn("p-159", cleaned)

            # Agent 4 Watchdog summarizes book health
            wd = audit_book_continuity("dmg", root, review_state=rstate)
            self.assertEqual(wd["decoded_pages"], 2)
            self.assertEqual(wd["infra_false_flags_count"], 1)

    def test_server_qa_sweep_clear_infra_and_watchdog_endpoints(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            root = ws / "dmg"
            (root / "pages_decoded").mkdir(parents=True)
            (root / "layouts").mkdir(parents=True)
            (root / "review_state.json").write_text(
                json.dumps({"p-159": {"status": "flagged", "note": "Auto-error: Read timed out."}}),
                encoding="utf-8",
            )
            (root / "pages_decoded" / "decoded_p-1.json").write_text(
                json.dumps(
                    {
                        "page_id": "p-1",
                        "pdf_page": 1,
                        "printed_page": 1,
                        "running_headers": [],
                        "blocks": [{"id": "p-1:b1", "role": "paragraph", "content": "Clean verified dungeon rules text."}],
                    }
                ),
                encoding="utf-8",
            )

            with patch.object(server, "WORKSPACE_DIR", ws):
                client = TestClient(server.app)
                r_sw = client.post("/api/books/dmg/qa-sweep", json={"clear_infra_flags": True, "allow_vlm": False})
                self.assertEqual(r_sw.status_code, 200)
                data = r_sw.json()
                self.assertEqual(data["cleared_infra_flags"], 1)
                self.assertEqual(data["auto_verified"], 1)

                r_wd = client.get("/api/books/dmg/watchdog")
                self.assertEqual(r_wd.status_code, 200)
                self.assertEqual(r_wd.json()["infra_false_flags_count"], 0)


if __name__ == "__main__":
    unittest.main()
