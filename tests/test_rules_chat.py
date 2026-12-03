"""Unit tests for `src/rules_chat.py` (10-page context budget, history compaction, follow-up rewrite, Direct vs Map-Reduce)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.rules_chat import (
    PAGE_CHARS,
    compact_chat_history,
    gather_page_candidates,
    rewrite_followup_query,
    run_rules_chat_turn,
)


class _StubLLM:
    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.stats = {"prompt_tokens": 0, "eval_tokens": 0}

    def is_reachable(self) -> bool:
        return True

    def chat(self, model: str, prompt: str, **kwargs) -> str:
        self.calls.append({"model": model, "prompt": prompt, "kwargs": kwargs})
        self.stats["prompt_tokens"] += len(prompt) // 4
        out = self._responses.pop(0) if self._responses else "Grounded answer [DMG p. 32]."
        self.stats["eval_tokens"] += max(1, len(out) // 4)
        return out


class _StubKB:
    def __init__(self, fast_hits: list[dict], drill_hits: list[dict] | None = None):
        self._fast = fast_hits
        self._drill = drill_hits or []

    def search_rules(self, query: str, **kwargs) -> list[dict]:
        return list(self._drill) if kwargs.get("mode") == "drill_down" else list(self._fast)

    def _connect(self):
        class _Ctx:
            def __enter__(self):
                class _Conn:
                    def execute(self, _sql):
                        class _Cur:
                            def fetchall(self):
                                return [{"book_id": "dmg"}]
                        return _Cur()
                return _Conn()
            def __exit__(self, *args):
                pass
        return _Ctx()


class TestRulesChat(unittest.TestCase):
    def _seed_pages(self, ws: Path, book_id: str, pages: dict[int, str]) -> None:
        pdir = ws / book_id / "pages_decoded"
        pdir.mkdir(parents=True, exist_ok=True)
        for pnum, content in pages.items():
            (pdir / f"decoded_p-{pnum}.json").write_text(
                json.dumps({
                    "page_id": f"p-{pnum}",
                    "pdf_page": pnum,
                    "printed_page": pnum - 1,
                    "running_headers": ["HIRELINGS"],
                    "blocks": [{"id": f"p-{pnum}:block_1", "role": "paragraph", "content": content}],
                }),
                encoding="utf-8",
            )

    def test_compact_chat_history_summarizes_when_over_1_page_budget(self):
        big_msgs = []
        for i in range(10):
            big_msgs.append({"role": "user", "content": f"Question {i}: " + ("sage fees " * 40)})
            big_msgs.append({"role": "assistant", "content": f"Answer {i}: " + ("cost 100 gp [DMG p. 33] " * 35)})
        big_msgs.append({"role": "user", "content": "What about exacting questions?"})

        stub = _StubLLM(["- Discussed sage costs (100-1000 gp/day) [DMG p. 33]."])
        summary, recent, did_sum = compact_chat_history(big_msgs, "", stub, model="gemma4:latest", max_chars=PAGE_CHARS)
        self.assertTrue(did_sum)
        self.assertIn("sage costs", summary)
        self.assertLessEqual(len(recent), 4)
        total_chars = len(summary) + sum(len(m["content"]) for m in recent)
        self.assertLessEqual(total_chars, PAGE_CHARS + 200)

    def test_followup_rewrite_resolves_pronouns(self):
        stub = _StubLLM(['{"search_query": "Cure Serious Wounds AD&D 1e cleric level 4 spell details", "intent": "detail_lookup"}'])
        recent = [
            {"role": "user", "content": "What are my level 4 cleric spells?"},
            {"role": "assistant", "content": "1. Cure Serious Wounds, 2. Neutralize Poison [PH p. 51]."},
        ]
        rq, intent = rewrite_followup_query("tell me more about the first one", recent, "", "", stub, "gemma4:latest")
        self.assertIn("Cure Serious Wounds", rq)
        self.assertEqual(intent, "detail_lookup")

    def test_direct_5_page_hydration_and_10_page_budget_slots(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            self._seed_pages(ws, "dmg", {
                32: "Sage ability and major/minor fields of study.",
                33: "Sage Special Fields table: Fauna, Flora, Geology.",
                34: "Sage question costs: Out of Fields 100/d, Major Field 500/d.",
            })
            kb = _StubKB(
                fast_hits=[
                    {"book_id": "dmg", "score": 0.92, "title": "Sage Costs", "node_type": "table", "citation": {"pdf_pages": [34]}, "graph_neighbors": []},
                    {"book_id": "dmg", "score": 0.85, "title": "Sage Fields", "node_type": "rule", "citation": {"pdf_pages": [33]}, "graph_neighbors": []},
                ]
            )
            stub = _StubLLM(["An exacting question in a major field costs 500 g.p./day [DMG p. 33]."])
            res = run_rules_chat_turn(
                messages=[{"role": "user", "content": "How much does a sage question cost?"}],
                kb=kb,
                workspace_dir=ws,
                llm_client=stub,
                model="gemma4:latest",
                max_pages=5,
                plan_text="Party needs sage advice before entering tomb.",
                narrative_text="Party returned to Greyhawk with a strange obsidian orb.",
                character_text="Aldric, Lv 7 Cleric, 2400 gp.",
            )
            self.assertEqual(res["strategy_used"], "direct_pages")
            self.assertEqual(res["stats"]["pages_sent"], 3)  # p-33, p-34 + seam p-32!
            self.assertIn("500 g.p./day", res["reply_markdown"])
            self.assertIn("plan", res["budget"]["slots"])
            self.assertIn("narrative", res["budget"]["slots"])
            self.assertIn("character", res["budget"]["slots"])
            self.assertIn("history", res["budget"]["slots"])
            self.assertIn("rules", res["budget"]["slots"])
            # Confirm all 4 campaign slots were included in the prompt sent to gemma4
            sent_prompt = stub.calls[-1]["prompt"]
            self.assertIn("Aldric, Lv 7 Cleric", sent_prompt)
            self.assertIn("obsidian orb", sent_prompt)
            self.assertIn("entering tomb", sent_prompt)

    def test_auto_map_reduce_triggers_on_broad_list_over_5_pages(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            self._seed_pages(ws, "dmg", {p: f"Cleric spell commentary page {p}: Spell_{p}" for p in range(40, 48)})
            fast_hits = [
                {"book_id": "dmg", "score": 0.9 - (i * 0.02), "title": f"Spells p.{p}", "node_type": "rule", "citation": {"pdf_pages": [p]}, "graph_neighbors": []}
                for i, p in enumerate(range(40, 48))
            ]
            kb = _StubKB(fast_hits=fast_hits)
            # 8 pages in batches of 3 -> 3 map calls + 1 reduce synthesis call
            stub = _StubLLM([
                "- Spell_40, Spell_41, Spell_42 [DMG p. 39-41]",
                "- Spell_43, Spell_44, Spell_45 [DMG p. 42-44]",
                "- Spell_46, Spell_47 [DMG p. 45-46]",
                "Complete list of spells across 8 pages: Spell_40..Spell_47 [DMG p. 39-46].",
            ])
            res = run_rules_chat_turn(
                messages=[{"role": "user", "content": "List all cleric spells"}],
                kb=kb,
                workspace_dir=ws,
                llm_client=stub,
                model="gemma4:latest",
                mode="auto",
                max_pages=5,
            )
            self.assertEqual(res["strategy_used"], "map_reduce")
            self.assertEqual(len(res["map_reduce_trace"]), 3)
            self.assertIn("Spell_40..Spell_47", res["reply_markdown"])


if __name__ == "__main__":
    unittest.main()
