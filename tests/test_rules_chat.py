"""Unit tests for `src/chat_intent.py`, `src/semantic_index.py` hierarchical pyramid drill-down, and `src/rules_chat.py`."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.book_summarizer import _split_chapter_into_sections
from src.chat_intent import analyze_chat_intent, parse_character_profile
from src.rules_chat import (
    PAGE_CHARS,
    compact_chat_history,
    gather_page_candidates,
    rewrite_followup_query,
    run_rules_chat_turn,
)
from src.semantic_index import RulesKnowledgeBase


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


class _OfflineHashEmbedder:
    """Fast deterministic 768-d embedder for unit tests (zero network calls)."""
    online = False
    model = "offline_hash_768_fallback"

    def _vec(self, text: str):
        import numpy as np
        v = np.zeros(768, dtype=np.float32)
        for tok in text.lower().split():
            h = hash(tok.strip(".,:;!?()[]")) % 768
            v[h] += 1.0
        n = float(np.linalg.norm(v))
        if n > 0:
            v /= n
        return v

    def embed_documents_batch(self, texts: list[str], batch_size: int = 32):
        return [self._vec(t) for t in texts], self.model

    def embed_query(self, text: str):
        return self._vec(text), self.model


class TestChatIntentAndPyramid(unittest.TestCase):
    def test_parse_character_profile_extracts_class_level_abilities_and_spells(self):
        txt = (
            "Aldric, Level 7 Cleric (WIS 16, STR 14, HP 44/44, AC 2).\n"
            "Memorized: Cure Serious Wounds, Neutralize Poison, Hold Person\n"
            "Spellbook: Detect Magic, Bless\n"
        )
        parsed = parse_character_profile(txt)
        self.assertTrue(parsed["present"])
        self.assertEqual(parsed["name"], "Aldric")
        self.assertEqual(parsed["class_name"], "cleric")
        self.assertEqual(parsed["level"], 7)
        self.assertEqual(parsed["abilities"]["WIS"], 16)
        self.assertIn("Cure Serious Wounds", parsed["memorized_spells"])
        self.assertIn("Bless", parsed["spellbook_spells"])

    def test_llm_5w1h_primary_and_local_vector_busy_fallback(self):
        """
        Proves ADR-016 (Zero-Regex, Zero-Synonym 5W+1H Router):
          - Tier 1 (`llm_5w1h`): micro-LLM JSON call grounded with SQLite's learned WHO concepts
            handles arbitrary phrasing ("first level", "level one", negations, comparisons, character sheet).
          - Tier 2 (`local_vector_5w1h`): automatically engages when `.9` is busy (`prefer_local_vector=True`)
            or raises/times out, using local embedder cosine similarity with ZERO LLM calls!
        """
        with tempfile.TemporaryDirectory() as td:
            kb = RulesKnowledgeBase(db_path=Path(td) / "vocab.db")
            kb.embedder = _OfflineHashEmbedder()
            kb.index_book(
                {
                    "book_id": "ph",
                    "pages": [
                        {
                            "pdf_page": 41,
                            "printed_page": 40,
                            "blocks": [
                                {
                                    "id": "p-41:b1",
                                    "role": "table",
                                    "content": "| First Level Cleric Spells |\n| --- |\n| Bless |\n| Cure Light Wounds |",
                                    "breadcrumb": ["SPELL TABLES (CLERIC)", "First Level"],
                                },
                            ],
                        },
                        {
                            "pdf_page": 42,
                            "printed_page": 41,
                            "blocks": [
                                {
                                    "id": "p-42:b1",
                                    "role": "table",
                                    "content": "| First Level Magic-User Spells |\n| --- |\n| Magic Missile |",
                                    "breadcrumb": ["SPELL TABLES (MAGIC-USER)", "First Level"],
                                },
                            ],
                        },
                    ],
                },
                {},
            )

            # 1. Tier 1 (`llm_5w1h`): verify SQLite's learned WHO concepts are injected into prompt!
            stub = _StubLLM([
                json.dumps({
                    "mode": "general_overview",
                    "needs_books": True,
                    "search_query": "first level cleric spells",
                    "who_targets": ["cleric"],
                    "who_exclusions": [],
                    "level_targets": [1],
                    "compared_entities": [],
                    "wants_list": True,
                    "wants_details": False,
                }),
                json.dumps({
                    "mode": "character_sheet_only",
                    "needs_books": False,
                    "search_query": "my spellbook",
                    "who_targets": [],
                    "who_exclusions": [],
                    "level_targets": [],
                    "compared_entities": [],
                    "wants_list": True,
                    "wants_details": False,
                }),
                json.dumps({
                    "mode": "compare_contrast",
                    "needs_books": True,
                    "search_query": "Compare Cure Serious Wounds vs Neutralize Poison",
                    "who_targets": [],
                    "who_exclusions": [],
                    "level_targets": [],
                    "compared_entities": ["Cure Serious Wounds", "Neutralize Poison"],
                    "wants_list": False,
                    "wants_details": True,
                }),
            ])

            r_ord = analyze_chat_intent("what are the first level cleric spells", kb=kb, llm_client=stub)
            self.assertEqual(r_ord["parser_tier"], "llm_5w1h")
            self.assertEqual(r_ord["mode"], "general_overview")
            self.assertEqual(r_ord["who_targets"], ["cleric"])
            self.assertEqual(r_ord["target_spell_levels"], [1])
            self.assertTrue(r_ord["wants_list"])
            # Confirm SQLite's learned WHO vocab (`cleric`, `magic_user`) was passed into the prompt!
            self.assertIn("cleric", stub.calls[0]["prompt"])
            self.assertIn("magic_user", stub.calls[0]["prompt"])

            r_sheet = analyze_chat_intent(
                "show me my spellbook",
                character_text="Aldric, Level 7 Cleric. Spellbook: Bless.",
                kb=kb,
                llm_client=stub,
            )
            self.assertEqual(r_sheet["mode"], "character_sheet_only")
            self.assertFalse(r_sheet["needs_books"])

            r_vs = analyze_chat_intent("Compare Cure Serious Wounds vs Neutralize Poison", kb=kb, llm_client=stub)
            self.assertEqual(r_vs["mode"], "compare_contrast")
            self.assertEqual(r_vs["compared_entities"], ["Cure Serious Wounds", "Neutralize Poison"])

            # 2. Tier 2 (`local_vector_5w1h`): `.9` busy (`prefer_local_vector=True`) -> 0 LLM calls!
            calls_before = len(stub.calls)
            r_busy = analyze_chat_intent(
                "what are the first level cleric spells",
                kb=kb,
                llm_client=stub,
                prefer_local_vector=True,
            )
            self.assertEqual(len(stub.calls), calls_before)  # ZERO calls sent to busy .9 LLM!
            self.assertEqual(r_busy["parser_tier"], "local_vector_5w1h")
            self.assertIn("cleric", r_busy["who_targets"])
            self.assertEqual(r_busy["target_spell_levels"], [1])

            # 3. Tier 2 automatic fallback when `.9` raises/times out!
            class _FailingLLM:
                def is_reachable(self) -> bool:
                    return True
                def chat(self, *args, **kwargs) -> str:
                    raise TimeoutError("LAN .9 server busy")

            r_timeout = analyze_chat_intent(
                "what are the first level cleric spells",
                kb=kb,
                llm_client=_FailingLLM(),
            )
            self.assertEqual(r_timeout["parser_tier"], "local_vector_5w1h")
            self.assertIn("cleric", r_timeout["who_targets"])

    def test_split_chapter_sections_inherits_pages_across_midpage_splits(self):
        # Simulates a section that starts after a page marker on printed p.33 (pdf p.34)
        ch_md = (
            "<!-- source: dmg pdf:34 printed:33 -->\n"
            "## Sages <sub>`[DMG p. 33]`</sub>\n"
            + ("Sage fields prose. " * 260)
            + "\n\n## Information Discovery Time And Cost Table <sub>`[DMG p. 33]`</sub>\n"
            + ("Table row detail. " * 260)
            + "\n\n## Continued Notes\n"
            + ("More mid-page notes with no new page comment. " * 140)
        )
        secs = _split_chapter_into_sections(ch_md, {"title": "HIRELINGS", "slug": "hirelings", "printed_pages": [33]})
        self.assertGreaterEqual(len(secs), 2)
        for s in secs:
            self.assertIn(33, s["printed_pages"])
            self.assertIn(34, s["pdf_pages"])

    def test_real_sqlite_hierarchical_book_chapter_section_page_block_drilldown(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "test_rules.db"
            kb = RulesKnowledgeBase(db_path=db_path)
            kb.embedder = _OfflineHashEmbedder()

            # Insert Level 0 leaf blocks (with printed_page = pdf_page - 1 offset!)
            book_json = {
                "book_id": "ph",
                "pages": [
                    {
                        "pdf_page": 52,
                        "printed_page": 51,
                        "blocks": [
                            {"id": "p-52:b1", "role": "header", "content": "Cleric 4th Level Spells", "breadcrumb": ["SPELLS", "Cleric 4th Level"]},
                            {"id": "p-52:b2", "role": "paragraph", "content": "Cure Serious Wounds: Heals 2d8+1 hit points. Range: Touch. Duration: Permanent.", "breadcrumb": ["SPELLS", "Cleric 4th Level"]},
                        ],
                    },
                    {
                        "pdf_page": 53,
                        "printed_page": 52,
                        "blocks": [
                            {"id": "p-53:b1", "role": "header", "content": "Neutralize Poison", "breadcrumb": ["SPELLS", "Cleric 4th Level"]},
                            {"id": "p-53:b2", "role": "paragraph", "content": "Neutralize Poison: Detoxifies any poison on touch. Duration: Permanent.", "breadcrumb": ["SPELLS", "Cleric 4th Level"]},
                        ],
                    },
                ],
            }
            kb.index_book(book_json, {})
            leaves = kb.get_leaf_nodes("ph")
            leaf_ids = [l["id"] for l in leaves]

            # Upsert Level 3 Book -> Level 2 Chapter -> Level 1 Section Pyramid + SUMMARIZES edges
            summary_nodes = [
                {
                    "id": "ph:book_summary",
                    "node_type": "book_summary",
                    "title": "Players Handbook (Book Brief)",
                    "breadcrumb": ["PH", "BOOK_BRIEF"],
                    "pages": [],
                    "content_markdown": "Core AD&D 1e player rules, classes, and complete cleric and magic-user spell lists.",
                },
                {
                    "id": "ph:ch_summary:spells",
                    "node_type": "chapter_summary",
                    "title": "Spells",
                    "breadcrumb": ["PH", "Spells"],
                    "pages": [51, 52],
                    "content_markdown": "Complete cleric, druid, magic-user, and illusionist spells including 4th level cleric spells.",
                },
                {
                    "id": "ph:sec_summary:cleric-4th",
                    "node_type": "section_summary",
                    "title": "Cleric 4th Level Spells",
                    "breadcrumb": ["PH", "Spells", "Cleric 4th Level Spells"],
                    "pages": [51, 52],
                    "content_markdown": "Covers Cure Serious Wounds (2d8+1 healing) and Neutralize Poison for 7th+ level clerics.",
                },
            ]
            summary_edges = [
                {"source": "ph:book_summary", "target": "ph:ch_summary:spells", "type": "SUMMARIZES"},
                {"source": "ph:ch_summary:spells", "target": "ph:sec_summary:cleric-4th", "type": "SUMMARIZES"},
            ] + [{"source": "ph:sec_summary:cleric-4th", "target": lid, "type": "SUMMARIZES"} for lid in leaf_ids]
            kb.upsert_summary_nodes("ph", summary_nodes, summary_edges)

            # Execute True Top-Down Pyramid Drill-Down!
            pyr = kb.hierarchical_drill_down("Cure Serious Wounds cleric level 4 spell", book_ids=["ph"])
            self.assertTrue(pyr["used_pyramid"])
            self.assertEqual(pyr["books"][0]["id"], "ph:book_summary")
            self.assertEqual(pyr["chapters"][0]["id"], "ph:ch_summary:spells")
            self.assertEqual(pyr["sections"][0]["id"], "ph:sec_summary:cleric-4th")
            # Confirm printed pages [51, 52] accurately resolved to pdf_pages [52, 53]!
            self.assertEqual(pyr["sections"][0]["pdf_pages"], [52, 53])
            self.assertTrue(any("Cure Serious Wounds" in b["content_markdown"] for b in pyr["blocks"]))

            # Also verify compare_contrast drills into BOTH Cure Serious Wounds and Neutralize Poison!
            ws = Path(td)
            pdir = ws / "ph" / "pages_decoded"
            pdir.mkdir(parents=True, exist_ok=True)
            for pdf_p, pr_p, body in [
                (52, 51, "### Cure Serious Wounds\nHeals 2d8+1 hit points. Range: Touch."),
                (53, 52, "### Neutralize Poison\nDetoxifies any poison in a creature or object."),
            ]:
                (pdir / f"decoded_p-{pdf_p}.json").write_text(
                    json.dumps({
                        "page_id": f"p-{pdf_p}",
                        "pdf_page": pdf_p,
                        "printed_page": pr_p,
                        "canonical_markdown": body,
                        "blocks": [{"id": f"p-{pdf_p}:b1", "role": "paragraph", "content": body}],
                    }),
                    encoding="utf-8",
                )

            stub = _StubLLM([
                json.dumps({
                    "mode": "compare_contrast",
                    "needs_books": True,
                    "search_query": "Compare Cure Serious Wounds vs Neutralize Poison",
                    "who_targets": [],
                    "who_exclusions": [],
                    "level_targets": [],
                    "compared_entities": ["Cure Serious Wounds", "Neutralize Poison"],
                    "wants_list": False,
                    "wants_details": True,
                }),
                "| Spell | Effect |\n|---|---|\n| Cure Serious Wounds | 2d8+1 HP [PH p. 51] |\n| Neutralize Poison | Detoxifies poison [PH p. 52] |",
            ])
            res = run_rules_chat_turn(
                messages=[{"role": "user", "content": "Compare Cure Serious Wounds vs Neutralize Poison"}],
                kb=kb,
                workspace_dir=ws,
                llm_client=stub,
                character_text="Aldric, Level 7 Cleric (WIS 16). Facing venomous giant spiders.",
            )
            self.assertEqual(res["intent_analysis"]["mode"], "compare_contrast")
            self.assertTrue(res["pyramid_trace"]["used_pyramid"])
            sent_prompt = stub.calls[-1]["prompt"]
            self.assertIn("COMPARE, CONTRAST & TACTICAL RECOMMENDATION", sent_prompt)
            self.assertIn("Cure Serious Wounds", sent_prompt)
            self.assertIn("Neutralize Poison", sent_prompt)
            self.assertIn("HEAT-BASED RULEBOOK CONTEXT", sent_prompt)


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

    def test_character_sheet_only_skips_book_retrieval(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            kb = _StubKB(fast_hits=[])
            stub = _StubLLM([
                json.dumps({
                    "mode": "character_sheet_only",
                    "needs_books": False,
                    "search_query": "Show me my spellbook",
                    "who_targets": [],
                    "who_exclusions": [],
                    "level_targets": [],
                    "compared_entities": [],
                    "wants_list": True,
                    "wants_details": False,
                }),
                "Your spellbook contains: Magic Missile, Sleep, Web.",
            ])
            res = run_rules_chat_turn(
                messages=[{"role": "user", "content": "Show me my spellbook"}],
                kb=kb,
                workspace_dir=ws,
                llm_client=stub,
                character_text="Morden, Level 3 Magic-User.\nSpellbook: Magic Missile, Sleep, Web.",
            )
            self.assertEqual(res["strategy_used"], "character_profile")
            self.assertEqual(res["intent_analysis"]["mode"], "character_sheet_only")
            self.assertEqual(res["stats"]["pages_sent"], 0)
            self.assertIn("CHARACTER SHEET FAST PATH", stub.calls[-1]["prompt"])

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
            stub = _StubLLM([
                json.dumps({
                    "mode": "specific_drilldown",
                    "needs_books": True,
                    "search_query": "How much does a sage question cost?",
                    "who_targets": [],
                    "who_exclusions": [],
                    "level_targets": [],
                    "compared_entities": [],
                    "wants_list": False,
                    "wants_details": True,
                }),
                "An exacting question in a major field costs 500 g.p./day [DMG p. 33].",
            ])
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
            stub = _StubLLM([
                json.dumps({
                    "mode": "general_overview",
                    "needs_books": True,
                    "search_query": "List all cleric spells",
                    "who_targets": ["cleric"],
                    "who_exclusions": [],
                    "level_targets": [],
                    "compared_entities": [],
                    "wants_list": True,
                    "wants_details": False,
                }),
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
