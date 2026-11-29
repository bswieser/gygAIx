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

            # 4. Polish revert (`DELETE /polish`) cleanly removes polished_markdown & returns raw MD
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


if __name__ == "__main__":
    unittest.main()
