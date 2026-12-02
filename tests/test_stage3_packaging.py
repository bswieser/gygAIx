import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import server
from src.book_compositor import compose_book_package, detect_book_role
from src.book_summarizer import (
    build_library_catalog,
    build_summary_graph_nodes_and_edges,
    summarize_book_package,
)
from src.semantic_index import Embedder768, RulesKnowledgeBase


def _seed_sample_book(book_root: Path, book_id: str = "sample_dmg") -> None:
    (book_root / "pages_decoded").mkdir(parents=True, exist_ok=True)
    (book_root / "assets").mkdir(parents=True, exist_ok=True)
    # Create dummy original + approved alternate assets
    (book_root / "assets" / "p-1_block_1.webp").write_bytes(b"RIFForig")
    (book_root / "assets" / "p-1_block_1_alt.webp").write_bytes(b"RIFFalt")

    book_map = {
        "book_id": book_id,
        "total_pages": 4,
        "toc_pages": [],
        "glossary_pages": [],
        "index_pages": [],
        "chapters": [
            {"title": "HIRELINGS", "printed_start": 33, "printed_end": 34, "pdf_start": 1, "pdf_end": 2, "subsections": []},
            {"title": "WATERBORNE ADVENTURES", "printed_start": 35, "printed_end": 35, "pdf_start": 3, "pdf_end": 3, "subsections": []},
        ],
    }
    (book_root / "book_map.json").write_text(json.dumps(book_map, indent=2), encoding="utf-8")
    (book_root / "glossary.json").write_text(
        json.dumps({"Sage": "An expert scholar hired for research.", "Henchman": "A loyal NPC retainer."}),
        encoding="utf-8",
    )

    p1 = {
        "page_id": "p-1",
        "pdf_page": 1,
        "printed_page": 33,
        "running_headers": ["HIRELINGS"],
        "blocks": [
            {"id": "p-1:block_1", "role": "header", "content": "SAGES"},
            {
                "id": "p-1:block_2",
                "role": "illustration",
                "content": "![Sage Library](assets/p-1_block_1.webp)\n\nA scholar consulting ancient tomes.",
                "asset_path": "assets/p-1_block_1.webp",
                "original_asset_path": "assets/p-1_block_1.webp",
                "active_asset_id": "alt_1",
                "asset_variants": [{"id": "alt_1", "label": "Photorealistic", "asset_path": "assets/p-1_block_1_alt.webp"}],
                "structured_visual": {"title": "Sage Library", "summary": "A scholar in a candlelit library."},
            },
            {
                "id": "p-1:block_3",
                "role": "paragraph",
                "content": "A Sage (q.v.) may be consulted about sea travel (See WATERBORNE ADVENTURES, p. 35) when planning an expedi-",
            },
            {
                "id": "p-1:block_4",
                "role": "table",
                "content": "| Field | General | Cost |\n| --- | --- | --- |\n| Out of Fields | 1-6 r. | 100 gp |",
            },
        ],
    }
    p2 = {
        "page_id": "p-2",
        "pdf_page": 2,
        "printed_page": 34,
        "running_headers": ["HIRELINGS"],
        "blocks": [
            {
                "id": "p-2:block_1",
                "role": "table",
                "content": "| Field | General | Cost |\n| --- | --- | --- |\n| Major Field | 1-4 r. | 1,000 gp |",
            },
            {
                "id": "p-2:block_2",
                "role": "paragraph",
                "content": "tion across uncharted oceans.",
                "stitched_from": "p-1:block_3",
            },
        ],
    }
    p3 = {
        "page_id": "p-3",
        "pdf_page": 3,
        "printed_page": 35,
        "running_headers": ["WATERBORNE ADVENTURES"],
        "blocks": [
            {"id": "p-3:block_1", "role": "header", "content": "WATERBORNE ADVENTURES"},
            {"id": "p-3:block_2", "role": "paragraph", "content": "Ships require crews and navigation charts (see p. 33 for sages)."},
        ],
    }
    for p in (p1, p2, p3):
        (book_root / "pages_decoded" / f"decoded_{p['page_id']}.json").write_text(json.dumps(p, indent=2), encoding="utf-8")


class TestStage3PackagingAndGraph(unittest.TestCase):
    def test_detect_book_role_profiles(self):
        self.assertEqual(detect_book_role("dmg")[0], "core_rules")
        self.assertEqual(detect_book_role("B4 The Lost City")[0], "adventure_module")
        self.assertEqual(detect_book_role("S1 Tomb of Horrors")[0], "adventure_module")
        self.assertEqual(detect_book_role("mm")[0], "bestiary")
        self.assertEqual(detect_book_role("dd")[0], "setting_supplement")

    def test_compositor_stitches_tables_resolves_links_and_uses_active_art(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "sample_dmg"
            _seed_sample_book(root, "sample_dmg")

            manifest = compose_book_package("sample_dmg", root, art_mode="active", single_file=True)
            self.assertEqual(manifest["stats"]["chapters"], 2)
            # Two split tables on p-1 and p-2 must merge into ONE continuous table!
            self.assertEqual(manifest["stats"]["tables"], 1)
            self.assertTrue((root / "package" / "manual" / "README.md").exists())
            self.assertTrue((root / "package" / "manual" / "book_pageless.md").exists())
            # Active approved variant copied into manual/assets/
            self.assertTrue((root / "package" / "manual" / "assets" / "p-1_block_1_alt.webp").exists())

            ch0_md = (root / "package" / "manual" / manifest["chapters"][0]["rel_path"]).read_text(encoding="utf-8")
            # Both rows present in single merged table
            self.assertIn("Out of Fields", ch0_md)
            self.assertIn("Major Field", ch0_md)
            # Cross-references rewritten into clickable links
            self.assertIn("[Sage](../glossary.md#sage)", ch0_md)
            self.assertIn("01-waterborne-adventures.md#waterborne-adventures", ch0_md)
            self.assertIn("01-waterborne-adventures.md#p35", ch0_md)

            reg = json.loads((root / "package" / "citation_registry.json").read_text(encoding="utf-8"))
            self.assertIn("gygaix://sample_dmg/hirelings", reg["by_uri"])
            self.assertEqual(reg["by_printed_page"]["35"], "chapters/01-waterborne-adventures.md#p35")

    def test_mapreduce_hash_caching_dual_speed_search_and_3d_graph(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            kn = Path(td) / "knowledge"
            root = ws / "sample_dmg"
            _seed_sample_book(root, "sample_dmg")

            # Pass 1: extractive Map-Reduce
            res1 = summarize_book_package("sample_dmg", root, extractive_only=True)
            self.assertEqual(res1["chapters_total"], 2)
            self.assertGreaterEqual(res1["sections_computed"], 2)
            self.assertEqual(res1["sections_cached"], 0)

            # Pass 2: unchanged content -> 100% cache hit!
            res2 = summarize_book_package("sample_dmg", root, extractive_only=True)
            self.assertEqual(res2["sections_computed"], 0)
            self.assertEqual(res2["sections_cached"], res1["sections_total"])
            self.assertEqual(res2["chapters_cached"], 2)

            # Library catalog Level 4
            cat = build_library_catalog(ws, kn)
            self.assertEqual(cat["total_books"], 1)
            self.assertTrue(cat["books"][0]["summarized"])

            # Index leaf + Map-Reduce pyramid into SQLite KB and test dual-speed search + 3D PCA graph
            kb = RulesKnowledgeBase(kn / "dnd_rules.db", embedder=Embedder768(dry_run=True))
            pages = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "pages_decoded").glob("*.json"))]
            kb.index_book({"book_id": "sample_dmg", "pages": pages}, {"Sage": "Expert scholar"})
            leaves = kb.get_leaf_nodes("sample_dmg")
            s_nodes, s_edges = build_summary_graph_nodes_and_edges("sample_dmg", res1, existing_leaf_nodes=leaves)
            up_stats = kb.upsert_summary_nodes("sample_dmg", s_nodes, s_edges)
            self.assertGreaterEqual(up_stats["summary_nodes_indexed"], 5)

            fast_hits = kb.search_rules("sage cost per day", mode="fast", top_k=5)
            self.assertTrue(fast_hits)
            self.assertTrue(all(h["node_type"] not in kb.SUMMARY_NODE_TYPES for h in fast_hits))

            drill_hits = kb.search_rules("waterborne adventures and hirelings", mode="drill_down", top_k=5)
            self.assertTrue(drill_hits)
            self.assertTrue(all(h["node_type"] in kb.SUMMARY_NODE_TYPES for h in drill_hits))

            sub = kb.get_graph_subgraph(book_id="sample_dmg", include_taxonomy_hubs=True, include_3d_pca=True)
            self.assertGreaterEqual(len(sub["nodes"]), 6)
            self.assertGreaterEqual(len(sub["links"]), 4)
            self.assertTrue(any(n["pca_x"] != 0.0 or n["pca_y"] != 0.0 for n in sub["nodes"]))

    def test_stage3_server_api_endpoints(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            kn = Path(td) / "knowledge"
            root = ws / "sample_dmg"
            _seed_sample_book(root, "sample_dmg")

            with patch.object(server, "WORKSPACE_DIR", ws), \
                 patch.object(server, "KNOWLEDGE_DIR", kn), \
                 patch.object(server, "KB_PATH", kn / "dnd_rules.db"), \
                 patch.object(server, "get_cached_embedder", return_value=Embedder768(dry_run=True)):
                client = TestClient(server.app)

                # UI views served cleanly
                self.assertEqual(client.get("/reader").status_code, 200)
                self.assertEqual(client.get("/graph").status_code, 200)
                self.assertEqual(client.get("/graph3d").status_code, 200)

                # Compose + Summarize + Package + Resolve + Library + Graph APIs
                r_comp = client.post("/api/books/sample_dmg/compose", json={"art_mode": "active"})
                self.assertEqual(r_comp.status_code, 200)
                self.assertEqual(r_comp.json()["manifest"]["stats"]["chapters"], 2)

                r_sum = client.post("/api/books/sample_dmg/summarize", json={"extractive_only": True})
                self.assertEqual(r_sum.status_code, 200)
                self.assertTrue(r_sum.json()["summary"]["book_brief"]["executive_summary"])

                r_man = client.get("/api/books/sample_dmg/manual/README.md")
                self.assertEqual(r_man.status_code, 200)
                self.assertIn("HIRELINGS", r_man.text)

                r_res = client.get("/api/resolve", params={"uri": "gygaix://sample_dmg/hirelings"})
                self.assertEqual(r_res.status_code, 200)
                self.assertIn("/reader?book=sample_dmg", r_res.json()["reader_url"])

                r_lib = client.get("/api/library")
                self.assertEqual(r_lib.status_code, 200)
                self.assertEqual(r_lib.json()["total_books"], 1)

                r_g = client.get("/api/graph/subgraph", params={"book_id": "sample_dmg"})
                self.assertEqual(r_g.status_code, 200)
                self.assertGreaterEqual(len(r_g.json()["nodes"]), 5)


if __name__ == "__main__":
    unittest.main()
