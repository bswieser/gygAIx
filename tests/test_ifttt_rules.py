"""Unit & API integration tests for Human-in-the-Loop IFTTT Learned Validation Rules."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import server
from src.ifttt_rules import (
    backtest_rule,
    delete_ifttt_rule,
    evaluate_ifttt_rules,
    load_corrections,
    load_ifttt_rules,
    mine_candidate_rules,
    record_layout_corrections,
    upsert_ifttt_rule,
)
from src.qa_agents import heal_page_autonomous
from src.rationalizer import rationalize_page


def _make_layout(pnum: int, blocks: list[dict], w: int = 1000, h: int = 1300) -> dict:
    return {
        "page_id": f"p-{pnum}",
        "page_metadata": {
            "page_id": f"p-{pnum}",
            "source_width": w,
            "source_height": h,
            "work_width": w,
            "work_height": h,
            "highres_width": w * 2,
            "highres_height": h * 2,
        },
        "blocks": blocks,
    }


def _make_decoded(pnum: int, blocks: list[dict], *, human_edited: bool = False) -> dict:
    return {
        "page_id": f"p-{pnum}",
        "human_edited": human_edited,
        "blocks": blocks,
    }


class _DummyOllamaClient:
    """Stub LLM client returning an empty clean rationalization response."""

    def chat(self, *args, **kwargs):
        return json.dumps({"makes_sense": True, "confidence": 0.9, "verdict": "No extra VLM fixes", "issues": [], "proposed_fixes": []})


class TestIFTTTRules(unittest.TestCase):
    def test_record_corrections_and_mine_candidate_rule(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Simulate 2 recurring manual fixes: user retagged pipe-delimited paragraphs -> table
            for pnum in (12, 47):
                old_lay = _make_layout(
                    pnum,
                    [
                        {"id": "block_01", "role": "paragraph", "bbox": [60, 200, 480, 420]},
                        {"id": "block_02", "role": "paragraph", "bbox": [520, 200, 940, 420]},
                    ],
                )
                new_lay = _make_layout(
                    pnum,
                    [
                        {"id": "block_01", "role": "table", "bbox": [60, 200, 480, 420]},
                        {"id": "block_02", "role": "paragraph", "bbox": [520, 200, 940, 420]},
                    ],
                )
                dec = _make_decoded(
                    pnum,
                    [
                        {
                            "id": f"p-{pnum}:block_01",
                            "role": "paragraph",
                            "content": "| Die | Result |\n|---|---|\n| 01-05 | Orc |\n| 06-10 | Goblin |",
                        },
                        {
                            "id": f"p-{pnum}:block_02",
                            "role": "paragraph",
                            "content": "Normal descriptive prose paragraph about dungeon corridors.",
                        },
                    ],
                )
                ev = record_layout_corrections(root, "testbook", pnum, old_lay, new_lay, dec)
                self.assertEqual(len(ev), 1)
                self.assertEqual(ev[0]["op"], "retag")
                self.assertEqual(ev[0]["old_role"], "paragraph")
                self.assertEqual(ev[0]["new_role"], "table")

            all_ev = load_corrections(root)
            self.assertEqual(len(all_ev), 2)

            candidates = mine_candidate_rules(root, "testbook", min_support=2)
            self.assertEqual(len(candidates), 1)
            cand = candidates[0]
            self.assertEqual(cand["support_count"], 2)
            self.assertEqual(cand["if"]["role"], "paragraph")
            self.assertTrue(cand["if"].get("has_pipes"))
            self.assertEqual(cand["then"], {"op": "retag", "new_role": "table"})

            # Once saved as active rule, miner shouldn't re-suggest the same pattern
            candidates_after = mine_candidate_rules(root, "testbook", min_support=2, existing_rules=[cand])
            self.assertEqual(candidates_after, [])

    def test_backtest_detects_verified_conflicts_and_unreviewed_matches(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "layouts").mkdir(parents=True)
            (root / "pages_decoded").mkdir(parents=True)

            # p-10 is human-verified and has a paragraph WITHOUT pipes (loose rule would conflict!)
            (root / "layouts" / "layout_p-10.json").write_text(
                json.dumps(_make_layout(10, [{"id": "block_01", "role": "paragraph", "bbox": [60, 180, 480, 350]}])),
                encoding="utf-8",
            )
            (root / "pages_decoded" / "decoded_p-10.json").write_text(
                json.dumps(_make_decoded(10, [{"id": "p-10:block_01", "role": "paragraph", "content": "Plain verified prose."}])),
                encoding="utf-8",
            )

            # p-11 is unreviewed and has a pipe table mistagged as paragraph
            (root / "layouts" / "layout_p-11.json").write_text(
                json.dumps(_make_layout(11, [{"id": "block_01", "role": "paragraph", "bbox": [60, 180, 480, 350]}])),
                encoding="utf-8",
            )
            (root / "pages_decoded" / "decoded_p-11.json").write_text(
                json.dumps(_make_decoded(11, [{"id": "p-11:block_01", "role": "paragraph", "content": "| A | B |\n| 1 | 2 |"}])),
                encoding="utf-8",
            )

            rstate = {"p-10": {"status": "verified"}, "p-11": {"status": "unreviewed"}}

            # Tight rule (has_pipes=True): 0 verified conflicts, 1 unreviewed match -> safe_to_auto_apply=True
            tight_rule = {
                "id": "tight_pipe",
                "name": "Tight pipe rule",
                "scope": "testbook",
                "mode": "auto_apply",
                "if": {"role": "paragraph", "has_pipes": True},
                "then": {"op": "retag", "new_role": "table"},
            }
            bt_tight = backtest_rule(tight_rule, root, "testbook", review_state=rstate)
            self.assertEqual(bt_tight["pages_scanned"], 2)
            self.assertEqual(bt_tight["verified_conflicts_count"], 0)
            self.assertEqual(bt_tight["unreviewed_matches_count"], 1)
            self.assertTrue(bt_tight["safe_to_auto_apply"])

            # Over-broad rule (matches ANY paragraph): conflicts on verified p-10!
            broad_rule = {
                "id": "broad_para",
                "name": "Over-broad paragraph retag",
                "scope": "testbook",
                "mode": "propose",
                "if": {"role": "paragraph"},
                "then": {"op": "retag", "new_role": "table"},
            }
            bt_broad = backtest_rule(broad_rule, root, "testbook", review_state=rstate)
            self.assertEqual(bt_broad["verified_conflicts_count"], 1)
            self.assertFalse(bt_broad["safe_to_auto_apply"])

    def test_rationalizer_surfaces_propose_ifttt_rule(self):
        layout = _make_layout(20, [{"id": "block_01", "role": "paragraph", "bbox": [60, 180, 480, 360]}])
        decoded = _make_decoded(
            20,
            [{"id": "p-20:block_01", "role": "paragraph", "content": "| Roll | Encounter |\n| 1 | Kobold |"}],
        )
        rules = [
            {
                "id": "r_pipe_propose",
                "name": "Pipe table propose",
                "scope": "global",
                "mode": "propose",
                "if": {"role": "paragraph", "has_pipes": True},
                "then": {"op": "retag", "new_role": "table"},
            }
        ]
        res = rationalize_page(
            layout,
            decoded,
            None,
            _DummyOllamaClient(),
            ifttt_rules=rules,
            book_id="dmg",
        )
        retags = [p for p in (res.get("proposed_fixes") or []) if p.get("op") == "retag" and p.get("block_id") == "block_01"]
        self.assertEqual(len(retags), 1)
        self.assertEqual(retags[0]["new_role"], "table")
        self.assertFalse(res.get("makes_sense"))

    def test_self_healer_executes_auto_apply_and_respects_verified_lock(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "layouts").mkdir(parents=True)
            (root / "pages_decoded").mkdir(parents=True)

            for pnum in (30, 31):
                (root / "layouts" / f"layout_p-{pnum}.json").write_text(
                    json.dumps(_make_layout(pnum, [{"id": "block_01", "role": "paragraph", "bbox": [60, 200, 480, 400]}])),
                    encoding="utf-8",
                )
                (root / "pages_decoded" / f"decoded_p-{pnum}.json").write_text(
                    json.dumps(
                        _make_decoded(
                            pnum,
                            [{"id": f"p-{pnum}:block_01", "role": "paragraph", "content": "| Col1 | Col2 |\n| 1 | 2 |"}],
                        )
                    ),
                    encoding="utf-8",
                )

            rules = [
                {
                    "id": "r_auto_pipe",
                    "name": "Auto pipe retag",
                    "scope": "dmg",
                    "mode": "auto_apply",
                    "if": {"role": "paragraph", "has_pipes": True},
                    "then": {"op": "retag", "new_role": "table"},
                }
            ]

            # p-30 unreviewed -> healed automatically + backup snapshot created!
            res_unrev = heal_page_autonomous(
                book_id="dmg",
                book_root=root,
                pnum=30,
                review_entry={"status": "unreviewed"},
                ifttt_rules=rules,
            )
            self.assertTrue(any("IFTTT" in a for a in res_unrev["actions_taken"]))
            updated_lay = json.loads((root / "layouts" / "layout_p-30.json").read_text(encoding="utf-8"))
            self.assertEqual(updated_lay["blocks"][0]["role"], "table")
            self.assertTrue((root / "qa_backups").exists())

            # p-31 human-verified -> untouched!
            res_ver = heal_page_autonomous(
                book_id="dmg",
                book_root=root,
                pnum=31,
                review_entry={"status": "verified"},
                ifttt_rules=rules,
            )
            self.assertEqual(res_ver.get("reason"), "human_protected")
            still_lay = json.loads((root / "layouts" / "layout_p-31.json").read_text(encoding="utf-8"))
            self.assertEqual(still_lay["blocks"][0]["role"], "paragraph")

    def test_fastapi_ifttt_endpoints_and_save_layout_telemetry(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ws_dir = tmp / "workspace"
            rules_path = tmp / "knowledge" / "ifttt_rules.json"
            bdir = ws_dir / "minibook"
            (bdir / "layouts").mkdir(parents=True)
            (bdir / "pages_decoded").mkdir(parents=True)

            # Seed two pages so we can save manual edits via PUT /layout and mine a rule
            for pnum in (1, 2):
                (bdir / "layouts" / f"layout_p-{pnum}.json").write_text(
                    json.dumps(_make_layout(pnum, [{"id": "block_01", "role": "paragraph", "bbox": [50, 150, 480, 350]}])),
                    encoding="utf-8",
                )
                (bdir / "pages_decoded" / f"decoded_p-{pnum}.json").write_text(
                    json.dumps(
                        _make_decoded(
                            pnum,
                            [{"id": f"p-{pnum}:block_01", "role": "paragraph", "content": "| X | Y |\n| 1 | 2 |"}],
                        )
                    ),
                    encoding="utf-8",
                )
            # Page 3 stays unreviewed with same pipe-table mistag so backtest finds 1 unreviewed match
            (bdir / "layouts" / "layout_p-3.json").write_text(
                json.dumps(_make_layout(3, [{"id": "block_01", "role": "paragraph", "bbox": [50, 150, 480, 350]}])),
                encoding="utf-8",
            )
            (bdir / "pages_decoded" / "decoded_p-3.json").write_text(
                json.dumps(
                    _make_decoded(
                        3,
                        [{"id": "p-3:block_01", "role": "paragraph", "content": "| X | Y |\n| 9 | 10 |"}],
                    )
                ),
                encoding="utf-8",
            )

            with patch.object(server, "WORKSPACE_DIR", ws_dir), patch.object(server, "IFTTT_RULES_PATH", rules_path):
                client = TestClient(server.app)

                # Save 2 manual layout retags via API -> should log to corrections.jsonl automatically
                for pnum in (1, 2):
                    resp = client.put(
                        f"/api/books/minibook/page/{pnum}/layout",
                        json={"blocks": [{"id": "block_01", "role": "table", "bbox": [50, 150, 480, 350]}]},
                    )
                    self.assertEqual(resp.status_code, 200)

                # GET /api/ifttt/rules should report 2 logged edits and 1 mined suggestion with 1 unreviewed match!
                r_list = client.get("/api/ifttt/rules?book_id=minibook")
                self.assertEqual(r_list.status_code, 200)
                data = r_list.json()
                self.assertEqual(data["corrections_count"], 2)
                self.assertEqual(len(data["suggestions"]), 1)
                sugg = data["suggestions"][0]
                self.assertEqual(sugg["backtest"]["verified_conflicts_count"], 0)
                self.assertEqual(sugg["backtest"]["unreviewed_matches_count"], 1)

                # POST /api/ifttt/rules saves the mined rule
                r_save = client.post(
                    "/api/ifttt/rules",
                    json={"book_id": "minibook", "rule": {**sugg, "mode": "auto_apply"}},
                )
                self.assertEqual(r_save.status_code, 200)
                saved_id = r_save.json()["rule"]["id"]
                self.assertEqual(len(load_ifttt_rules(rules_path)), 1)

                # POST /api/ifttt/backtest works on arbitrary draft rules
                r_bt = client.post(
                    "/api/ifttt/backtest",
                    json={
                        "book_id": "minibook",
                        "rule": {
                            "if": {"role": "paragraph", "has_pipes": True},
                            "then": {"op": "retag", "new_role": "table"},
                        },
                    },
                )
                self.assertEqual(r_bt.status_code, 200)
                self.assertEqual(r_bt.json()["backtest"]["unreviewed_matches_count"], 1)

                # DELETE /api/ifttt/rules/{id}
                r_del = client.delete(f"/api/ifttt/rules/{saved_id}")
                self.assertEqual(r_del.status_code, 200)
                self.assertEqual(len(load_ifttt_rules(rules_path)), 0)


if __name__ == "__main__":
    unittest.main()
