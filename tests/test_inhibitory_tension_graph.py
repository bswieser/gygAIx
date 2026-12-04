"""
Comprehensive Test Suite for ADR-015:
Sparse Inhibitory / Tension Graph & Signed Lateral Inhibition ("Mexican-Hat" Retrieval).

Zero-network, deterministic proof covering:
  1. Book-agnostic sibling clique learning (`DISJOINT_SIBLING`) on a Sci-Fi manual (0 D&D words!)
  2. TOC-derived sibling clique learning (`book_map["chapters"] -> subsections`)
  3. Multi-target exemption (comparing two siblings keeps BOTH hot while cooling a third!)
  4. Winner-take-all homonym lateral inhibition (`CONTRASTS_WITH`) + equal-heat comparison exemption
  5. Explicit `OVERRIDES` (World House Rules) & `INHIBITS` (counter-rules) suppression
  6. Strict sparsity bound guarantee (per-node cap <= 3; never O(N^2)!)
  7. Negative control: no false `CONTRASTS_WITH` inside same chapter or with high vocabulary overlap
  8. End-to-end `run_rules_chat_turn` integration verifying zero hardcoded rival lists!
"""

from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

from src.chat_intent import analyze_chat_intent
from src.factoid_graph import extract_inhibitory_tension_edges
from src.heat_retriever import pack_hot_block_spans, retrieve_hot_chunks
from src.rules_chat import run_rules_chat_turn
from src.semantic_index import RulesKnowledgeBase


class _OfflineHashEmbedder:
    """Deterministic zero-network 768-d bag-of-words embedder for fast unit tests."""

    online = False
    model = "offline_hash_768_fallback"

    def _vec(self, text: str):
        import numpy as np
        vec = np.zeros(768, dtype=np.float32)
        for tok in (text or "").lower().split():
            clean = "".join(ch for ch in tok if ch.isalnum())
            if len(clean) < 2:
                continue
            h = int(hashlib.md5(clean.encode("utf-8")).hexdigest()[:8], 16)
            vec[h % 768] += 1.0
        n = float(np.linalg.norm(vec))
        if n > 0:
            vec /= n
        return vec

    def embed_documents_batch(self, texts: list[str], batch_size: int = 32):
        return [self._vec(t) for t in texts], self.model

    def embed_query(self, text: str):
        return self._vec(text), self.model


class _StubChatLLM:
    """Records prompts sent to the LLM without touching any network endpoint."""

    def __init__(self, reply: str = "Grounded reply [BOOK p. 1]."):
        self.reply = reply
        self.prompts: list[str] = []
        self.stats = {"prompt_tokens": 0, "eval_tokens": 0}

    def is_reachable(self) -> bool:
        return True

    def chat(self, model: str, prompt: str, **kwargs: Any) -> str:
        self.prompts.append(prompt)
        self.stats["prompt_tokens"] += max(1, len(prompt) // 4)
        self.stats["eval_tokens"] += 32
        return self.reply


def _make_scifi_manual() -> dict[str, Any]:
    """100% non-D&D Sci-Fi Field Manual fixture (zero D&D vocabulary anywhere)."""
    return {
        "book_id": "star_manual",
        "pages": [
            {
                "pdf_page": 10,
                "printed_page": 10,
                "blocks": [
                    {
                        "id": "p-10:b1",
                        "role": "table",
                        "content": "| 1st Level Scout Abilities |\n| --- |\n| Track Beacon |\n| Thermal Camouflage |\n| Low-Orbit Scan |",
                        "breadcrumb": ["ABILITY TABLES (SCOUT)", "1st Level"],
                    },
                    {
                        "id": "p-10:b2",
                        "role": "table",
                        "content": "| 3rd Level Scout Abilities |\n| --- |\n| Orbital Drop Stealth |\n| Void Phase |",
                        "breadcrumb": ["ABILITY TABLES (SCOUT)", "3rd Level"],
                    },
                ],
            },
            {
                "pdf_page": 11,
                "printed_page": 11,
                "blocks": [
                    {
                        "id": "p-11:b1",
                        "role": "table",
                        "content": "| 1st Level Engineer Abilities |\n| --- |\n| Overclock Thruster |\n| Hull Patch |\n| Capacitor Shunt |",
                        "breadcrumb": ["ABILITY TABLES (ENGINEER)", "1st Level"],
                    },
                ],
            },
            {
                "pdf_page": 12,
                "printed_page": 12,
                "blocks": [
                    {
                        "id": "p-12:b1",
                        "role": "table",
                        "content": "| 1st Level Medic Abilities |\n| --- |\n| Nanite Suture |\n| Cryo Stabilize |\n| Antitoxin Injector |",
                        "breadcrumb": ["ABILITY TABLES (MEDIC)", "1st Level"],
                    },
                ],
            },
        ],
    }


class InhibitoryTensionGraphTests(unittest.TestCase):
    def test_01_scifi_book_agnostic_sibling_learning_and_auto_inhibition(self):
        """
        Proves ADR-015 learns `DISJOINT_SIBLING` cliques purely from a non-D&D Sci-Fi book
        and automatically cools rival roles (`engineer`, `medic`) + wrong levels (`3rd`)
        with ZERO `who_exclusions` passed in!
        """
        with tempfile.TemporaryDirectory() as td:
            kb = RulesKnowledgeBase(db_path=Path(td) / "scifi.db")
            kb.embedder = _OfflineHashEmbedder()
            kb.index_book(_make_scifi_manual(), {})

            # Verify SQLite automatically learned symmetric DISJOINT_SIBLING cliques for WHO & HOW:level
            with kb._connect() as conn:
                sib_edges = {
                    (r["source"], r["target"])
                    for r in conn.execute("SELECT source, target FROM edges WHERE rel_type = 'DISJOINT_SIBLING'").fetchall()
                }
            self.assertIn(("who:scout", "who:engineer"), sib_edges)
            self.assertIn(("who:scout", "who:medic"), sib_edges)
            self.assertIn(("who:engineer", "who:medic"), sib_edges)
            self.assertIn(("how:level:1", "how:level:3"), sib_edges)

            # Query ONLY `who_targets=["scout"]` and `level_targets=[1]` with ZERO `who_exclusions`!
            res = retrieve_hot_chunks(
                sub_queries=[{"role": "primary", "query": "1st level scout abilities table", "weight": 1.0}],
                kb=kb,
                book_map_hits=[],
                book_ids=["star_manual"],
                who_targets=["scout"],
                who_exclusions=[],  # ZERO manual exclusions!
                level_targets=[1],
                prefer_tables=True,
            )
            stats = res["graph_5w1h_stats"]
            self.assertIn("engineer", stats["learned_inhibited_siblings"])
            self.assertIn("medic", stats["learned_inhibited_siblings"])
            self.assertGreaterEqual(stats["sibling_cooled"], 2)
            self.assertGreaterEqual(stats["level_cooled"], 1)

            hot = res["hot_blocks"]
            self.assertTrue(hot)
            self.assertIn("Track Beacon", hot[0]["content_markdown"])

            packed_md, _ = pack_hot_block_spans(hot, max_chars=4000, min_heat_ratio=0.45)
            self.assertIn("Track Beacon", packed_md)
            self.assertNotIn("Overclock Thruster", packed_md)   # Engineer auto-inhibited!
            self.assertNotIn("Nanite Suture", packed_md)        # Medic auto-inhibited!
            self.assertNotIn("Orbital Drop Stealth", packed_md) # 3rd Level auto-inhibited!

    def test_02_toc_derived_faction_sibling_clique_inhibition(self):
        """
        Proves `DISJOINT_SIBLING` cliques are also learned straight from `book_map["chapters"]`
        subsection lists even without parenthetical headers!
        """
        with tempfile.TemporaryDirectory() as td:
            kb = RulesKnowledgeBase(db_path=Path(td) / "factions.db")
            kb.embedder = _OfflineHashEmbedder()
            book_map = {
                "chapters": [
                    {
                        "title": "FACTIONS",
                        "printed_start": 1,
                        "printed_end": 10,
                        "subsections": [
                            {"title": "Terran", "printed_page": 2},
                            {"title": "Jovian", "printed_page": 5},
                            {"title": "Belter", "printed_page": 8},
                        ],
                    }
                ]
            }
            book_json = {
                "book_id": "expanse",
                "pages": [
                    {
                        "pdf_page": 2,
                        "printed_page": 2,
                        "blocks": [
                            {"id": "p-2:b1", "role": "header", "content": "Terran", "breadcrumb": ["FACTIONS", "Terran"]},
                            {"id": "p-2:b2", "role": "paragraph", "content": "Terran fleet doctrine relies on heavy dreadnought railguns and orbital defense grids.", "breadcrumb": ["FACTIONS", "Terran"]},
                        ],
                    },
                    {
                        "pdf_page": 5,
                        "printed_page": 5,
                        "blocks": [
                            {"id": "p-5:b1", "role": "header", "content": "Jovian", "breadcrumb": ["FACTIONS", "Jovian"]},
                            {"id": "p-5:b2", "role": "paragraph", "content": "Jovian fleet doctrine deploys atmospheric skimmers around gas giant moons.", "breadcrumb": ["FACTIONS", "Jovian"]},
                        ],
                    },
                    {
                        "pdf_page": 8,
                        "printed_page": 8,
                        "blocks": [
                            {"id": "p-8:b1", "role": "header", "content": "Belter", "breadcrumb": ["FACTIONS", "Belter"]},
                            {"id": "p-8:b2", "role": "paragraph", "content": "Belter fleet doctrine uses asteroid ambush freighters and high-G stealth darts.", "breadcrumb": ["FACTIONS", "Belter"]},
                        ],
                    },
                ],
            }
            kb.index_book(book_json, {}, book_map=book_map)

            with kb._connect() as conn:
                sibs = {
                    (r["source"], r["target"])
                    for r in conn.execute("SELECT source, target FROM edges WHERE rel_type = 'DISJOINT_SIBLING'").fetchall()
                }
            self.assertIn(("who:terran", "who:jovian"), sibs)
            self.assertIn(("who:terran", "who:belter"), sibs)

            res = retrieve_hot_chunks(
                sub_queries=[{"role": "primary", "query": "terran fleet doctrine", "weight": 1.0}],
                kb=kb,
                book_map_hits=[],
                book_ids=["expanse"],
                who_targets=["terran"],
            )
            self.assertIn("jovian", res["graph_5w1h_stats"]["learned_inhibited_siblings"])
            self.assertIn("belter", res["graph_5w1h_stats"]["learned_inhibited_siblings"])
            self.assertGreaterEqual(res["graph_5w1h_stats"]["sibling_cooled"], 1)
            self.assertIn("Terran", res["hot_blocks"][0]["title"])

    def test_03_multi_target_exemption_for_comparisons(self):
        """
        Proves comparing TWO siblings (`who_targets=["scout", "engineer"]`) does NOT
        mutually inhibit them, while STILL inhibiting the unrequested 3rd sibling (`medic`)!
        """
        with tempfile.TemporaryDirectory() as td:
            kb = RulesKnowledgeBase(db_path=Path(td) / "cmp.db")
            kb.embedder = _OfflineHashEmbedder()
            kb.index_book(_make_scifi_manual(), {})

            res = retrieve_hot_chunks(
                sub_queries=[
                    {"role": "entity_a", "query": "1st level scout abilities", "weight": 1.0},
                    {"role": "entity_b", "query": "1st level engineer abilities", "weight": 1.0},
                ],
                kb=kb,
                book_map_hits=[],
                book_ids=["star_manual"],
                who_targets=["scout", "engineer"],
                level_targets=[1],
                prefer_tables=True,
            )
            learned_sibs = res["graph_5w1h_stats"]["learned_inhibited_siblings"]
            self.assertNotIn("scout", learned_sibs)
            self.assertNotIn("engineer", learned_sibs)
            self.assertIn("medic", learned_sibs)

            packed_md, _ = pack_hot_block_spans(res["hot_blocks"], max_chars=5000, min_heat_ratio=0.45)
            self.assertIn("Track Beacon", packed_md)       # Scout preserved!
            self.assertIn("Overclock Thruster", packed_md) # Engineer preserved!
            self.assertNotIn("Nanite Suture", packed_md)   # Medic still inhibited!

    def test_04_homonym_winner_take_all_lateral_inhibition_and_equal_heat_exemption(self):
        """
        Proves `CONTRASTS_WITH` edges auto-wire homonyms across disjoint chapters (both Sci-Fi
        `Plasma Charge` vs `Cavalry Charge` and D&D `Magic Missile` vs `Missile Discharge`),
        fire winner-take-all lateral inhibition on specific lookups, and stay dormant on equal-heat comparisons!
        """
        with tempfile.TemporaryDirectory() as td:
            kb = RulesKnowledgeBase(db_path=Path(td) / "homonym.db")
            kb.embedder = _OfflineHashEmbedder()
            book_json = {
                "book_id": "mixed",
                "pages": [
                    {
                        "pdf_page": 20,
                        "printed_page": 20,
                        "blocks": [
                            {"id": "p-20:b1", "role": "header", "content": "Plasma Charge", "breadcrumb": ["REACTOR ENGINEERING"]},
                            {"id": "p-20:b2", "role": "paragraph", "content": "Injecting deuterium plasma charge into magnetic containment coils raises fusion core output by forty megawatts.", "breadcrumb": ["REACTOR ENGINEERING"]},
                        ],
                    },
                    {
                        "pdf_page": 85,
                        "printed_page": 85,
                        "blocks": [
                            {"id": "p-85:b1", "role": "header", "content": "Cavalry Charge", "breadcrumb": ["GROUND TACTICS"]},
                            {"id": "p-85:b2", "role": "paragraph", "content": "Mounted lancers executing a full gallop cavalry charge gain double lance momentum against infantry formations.", "breadcrumb": ["GROUND TACTICS"]},
                        ],
                    },
                    {
                        "pdf_page": 68,
                        "printed_page": 67,
                        "blocks": [
                            {"id": "p-68:b1", "role": "header", "content": "Magic Missile (Evocation)", "breadcrumb": ["MAGIC-USER SPELLS"]},
                            {"id": "p-68:b2", "role": "property_list", "content": "**Level:** 1\n**Range:** 6'' + 1''/level\n**Casting Time:** 1 segment", "structured_kv": {"Level": "1"}, "breadcrumb": ["MAGIC-USER SPELLS"]},
                            {"id": "p-68:b3", "role": "paragraph", "content": "Explanation/Description: Use of the magic missile evocation creates glowing arcane darts inflicting 1d4+1 unerring force hits.", "breadcrumb": ["MAGIC-USER SPELLS"]},
                        ],
                    },
                    {
                        "pdf_page": 104,
                        "printed_page": 103,
                        "blocks": [
                            {"id": "p-104:b1", "role": "header", "content": "Missile Discharge", "breadcrumb": ["COMBAT PROCEDURES"]},
                            {"id": "p-104:b2", "role": "paragraph", "content": "Archers and slingers declare ballistic bowshot trajectory before rolling dexterity encumbrance penalties in outdoor wind.", "breadcrumb": ["COMBAT PROCEDURES"]},
                        ],
                    },
                ],
            }
            kb.index_book(book_json, {})

            with kb._connect() as conn:
                contrast_pairs = {
                    (r["source"], r["target"])
                    for r in conn.execute("SELECT source, target FROM edges WHERE rel_type = 'CONTRASTS_WITH'").fetchall()
                }
            leaves = {n["title"]: n["id"] for n in kb.get_leaf_nodes("mixed")}
            mm_id = leaves["Magic Missile (Evocation)"]
            md_id = leaves["Missile Discharge"]
            pc_id = leaves["Plasma Charge"]
            cc_id = leaves["Cavalry Charge"]
            self.assertIn((mm_id, md_id), contrast_pairs)
            self.assertIn((md_id, mm_id), contrast_pairs)
            self.assertIn((pc_id, cc_id), contrast_pairs)

            # 1. Winner-take-all on "tell me about magic missile": Magic Missile inhibits Missile Discharge!
            res_mm = retrieve_hot_chunks(
                sub_queries=[{"role": "primary", "query": "tell me about magic missile", "weight": 1.0}],
                kb=kb,
                book_map_hits=[],
                book_ids=["mixed"],
            )
            self.assertGreaterEqual(res_mm["graph_5w1h_stats"]["homonym_inhibited"], 1)
            self.assertEqual(res_mm["hot_blocks"][0]["id"], mm_id)
            packed_mm, _ = pack_hot_block_spans(res_mm["hot_blocks"], max_chars=4000, min_heat_ratio=0.45)
            self.assertIn("1d4+1", packed_mm)
            self.assertNotIn("Archers and slingers", packed_mm)

            # 2. Equal-heat comparison ("plasma charge" vs "cavalry charge") keeps BOTH hot!
            res_eq = retrieve_hot_chunks(
                sub_queries=[
                    {"role": "entity_a", "query": "plasma charge deuterium magnetic containment", "weight": 1.0},
                    {"role": "entity_b", "query": "cavalry charge mounted lancers gallop", "weight": 1.0},
                ],
                kb=kb,
                book_map_hits=[],
                book_ids=["mixed"],
            )
            top2_ids = {b["id"] for b in res_eq["hot_blocks"][:2]}
            self.assertEqual(top2_ids, {pc_id, cc_id})

    def test_05_explicit_overrides_and_inhibits_house_rule_suppression(self):
        """
        Proves `OVERRIDES` (World House Rule overriding RAW) and `INHIBITS` (counter-rule
        negating a spell) fire cleanly in Pass 2!
        """
        with tempfile.TemporaryDirectory() as td:
            kb = RulesKnowledgeBase(db_path=Path(td) / "ovr.db")
            kb.embedder = _OfflineHashEmbedder()
            book_json = {
                "book_id": "rules",
                "pages": [
                    {
                        "pdf_page": 61,
                        "printed_page": 61,
                        "blocks": [
                            {"id": "p-61:b1", "role": "header", "content": "Weapon Speed Factor Segments", "breadcrumb": ["COMBAT"]},
                            {"id": "p-61:b2", "role": "paragraph", "content": "Initiative ties are broken by comparing weapon speed factor segments per round.", "breadcrumb": ["COMBAT"]},
                        ],
                    },
                    {
                        "pdf_page": 200,
                        "printed_page": 200,
                        "blocks": [
                            {"id": "p-200:b1", "role": "header", "content": "House Rule: Simple Side d6 Initiative", "breadcrumb": ["WORLD HOUSE RULES"]},
                            {"id": "p-200:b2", "role": "paragraph", "content": "Our campaign ignores weapon speed factor segments and resolves group initiative with a simple side 1d6 roll.", "breadcrumb": ["WORLD HOUSE RULES"]},
                        ],
                    },
                    {
                        "pdf_page": 70,
                        "printed_page": 70,
                        "blocks": [
                            {"id": "p-70:b1", "role": "header", "content": "Sleep Spell", "breadcrumb": ["SPELLS"]},
                            {"id": "p-70:b2", "role": "paragraph", "content": "The sleep spell puts up to 4d4 hit dice of creatures into comatose slumber.", "breadcrumb": ["SPELLS"]},
                        ],
                    },
                    {
                        "pdf_page": 99,
                        "printed_page": 99,
                        "blocks": [
                            {"id": "p-99:b1", "role": "header", "content": "Undead Sleep Immunity", "breadcrumb": ["MONSTERS"]},
                            {"id": "p-99:b2", "role": "paragraph", "content": "Undead creatures such as skeletons and zombies are completely immune to sleep and charm effects.", "breadcrumb": ["MONSTERS"]},
                        ],
                    },
                ],
            }
            kb.index_book(book_json, {})
            by_title = {n["title"]: n["id"] for n in kb.get_leaf_nodes("rules")}
            raw_init = by_title["Weapon Speed Factor Segments"]
            house_init = by_title["House Rule: Simple Side d6 Initiative"]
            sleep_id = by_title["Sleep Spell"]
            undead_id = by_title["Undead Sleep Immunity"]

            kb.add_inhibitory_edge(house_init, raw_init, "OVERRIDES")
            kb.add_inhibitory_edge(undead_id, sleep_id, "INHIBITS")

            # A. Active World House Rule overrides RAW Weapon Speed Segments!
            res_hr = retrieve_hot_chunks(
                sub_queries=[{"role": "primary", "query": "weapon speed factor segments initiative", "weight": 1.0}],
                kb=kb,
                book_map_hits=[],
                book_ids=["rules"],
                active_overrides=[house_init],
            )
            self.assertGreaterEqual(res_hr["graph_5w1h_stats"]["override_inhibited"], 1)
            self.assertEqual(res_hr["hot_blocks"][0]["id"], house_init)
            self.assertIn("active:OVERRIDES", res_hr["hot_blocks"][0]["signals"])
            # RAW rule heat was strongly suppressed below the house rule!
            raw_after = next((b["heat"] for b in res_hr["hot_blocks"] if b["id"] == raw_init), 0.0)
            self.assertLess(raw_after, res_hr["hot_blocks"][0]["heat"] * 0.5)

            # B. Warm winning counter-rule (`Undead Sleep Immunity`) inhibits `Sleep Spell`!
            res_un = retrieve_hot_chunks(
                sub_queries=[
                    {"role": "primary", "query": "undead skeletons zombies sleep immunity", "weight": 1.0},
                    {"role": "spell_ref", "query": "sleep spell comatose slumber hit dice", "weight": 0.65},
                ],
                kb=kb,
                book_map_hits=[],
                book_ids=["rules"],
            )
            self.assertEqual(res_un["hot_blocks"][0]["id"], undead_id)
            self.assertGreaterEqual(res_un["graph_5w1h_stats"]["override_inhibited"], 1)

    def test_06_sparsity_bound_never_quadratic(self):
        """
        Proves inhibitory extraction stays strictly sparse (per-node CONTRASTS_WITH cap <= 3,
        never an O(N^2) dense dissimilarity graph!) even when every homonym noun appears
        across 6 disjoint chapters (5 cross-chapter candidates per node).
        """
        nouns = [
            "Beacon", "Relay", "Turbine", "Charge", "Pulse",
            "Anchor", "Vector", "Prism", "Conduit", "Matrix",
        ]
        chapter_vocabs = [
            "neutron fusion deuterium tokamak coolant stator",
            "cavalry lance stirrup gallop pennant platoon",
            "botanical chlorophyll xylem stamen blossom orchard",
            "maritime sextant keelboard starboard rudder harbor",
            "jurisprudence magistrate statute verdict affidavit counsel",
            "metallurgy crucible foundry annealing ingot bellows",
        ]
        nodes = []
        for ch_idx, vocab in enumerate(chapter_vocabs):
            for k, noun in enumerate(nouns):
                nid = f"b:c{ch_idx}:n{k}"
                nodes.append({
                    "id": nid,
                    "node_type": "rule",
                    "title": f"{noun} Calibration",
                    "breadcrumb": [f"CHAPTER_{ch_idx}"],
                    "pages": [ch_idx * 20 + k + 1],
                    "content_markdown": f"{vocab}.",
                })
        edges = extract_inhibitory_tension_edges(nodes, [], book_map=None, max_contrasts_per_node=3)
        deg: dict[str, int] = {}
        for e in edges:
            if e["type"] == "CONTRASTS_WITH":
                deg[e["source"]] = deg.get(e["source"], 0) + 1
        self.assertTrue(deg)
        self.assertLessEqual(max(deg.values()), 3)
        # 60 nodes -> O(N^2) would be 3,540 directed edges; sparse cap must stay <= 60 * 3 = 180!
        self.assertLessEqual(len(edges), len(nodes) * 3)

    def test_07_negative_control_same_chapter_and_high_overlap_no_false_contrasts(self):
        """
        Proves `CONTRASTS_WITH` NEVER links related rules inside the same chapter OR
        cross-chapter rules that genuinely share high contextual vocabulary (Jaccard >= 0.14).
        """
        nodes = [
            {
                "id": "n1",
                "node_type": "rule",
                "title": "Shield Wall",
                "breadcrumb": ["COMBAT"],
                "pages": [10],
                "content_markdown": "Infantry interlock heavy wooden bucklers to resist pike thrusts along the frontline.",
            },
            {
                "id": "n2",
                "node_type": "rule",
                "title": "Shield Bash",
                "breadcrumb": ["COMBAT"],
                "pages": [14],
                "content_markdown": "Warriors slam metal rims into opponents causing stun knockback.",
            },
            {
                "id": "n3",
                "node_type": "rule",
                "title": "Alchemy Flask",
                "breadcrumb": ["EQUIPMENT"],
                "pages": [30],
                "content_markdown": "Volatile alchemical glass bottle igniting naphtha oil flames across stone flagstones.",
            },
            {
                "id": "n4",
                "node_type": "rule",
                "title": "Alchemy Flask Rules",
                "breadcrumb": ["TREASURE"],
                "pages": [90],
                "content_markdown": "Volatile alchemical glass bottle igniting naphtha oil flames during dungeon combat.",
            },
        ]
        edges = extract_inhibitory_tension_edges(nodes, [], book_map=None)
        contrast_edges = [e for e in edges if e["type"] == "CONTRASTS_WITH"]
        self.assertEqual(contrast_edges, [])

    def test_08_end_to_end_rules_chat_turn_zero_hardcoded_rivals(self):
        """
        End-to-end `run_rules_chat_turn` proving:
          - `analyze_chat_intent` returns `excluded_classes == []` (zero hardcoded rival lists!),
          - SQLite's learned `DISJOINT_SIBLING` graph dynamically inhibits Magic-User & Druid on
            "what are the level 1 cleric spells",
          - `CONTRASTS_WITH` suppresses `Missile Discharge` on "tell me about magic missile"!
        """
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            kb = RulesKnowledgeBase(db_path=ws / "e2e.db")
            kb.embedder = _OfflineHashEmbedder()
            book_json = {
                "book_id": "ph",
                "pages": [
                    {
                        "pdf_page": 41,
                        "printed_page": 40,
                        "blocks": [
                            {
                                "id": "p-41:b1",
                                "role": "table",
                                "content": "| First Level Cleric Spells |\n| --- |\n| Bless |\n| Command |\n| Cure Light Wounds |",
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
                                "content": "| First Level Magic-User Spells |\n| --- |\n| Burning Hands |\n| Charm Person |\n| Magic Missile |",
                                "breadcrumb": ["SPELL TABLES (MAGIC-USER)", "First Level"],
                            },
                        ],
                    },
                    {
                        "pdf_page": 43,
                        "printed_page": 42,
                        "blocks": [
                            {
                                "id": "p-43:b1",
                                "role": "table",
                                "content": "| First Level Druid Spells |\n| --- |\n| Entangle |\n| Faerie Fire |",
                                "breadcrumb": ["SPELL TABLES (DRUID)", "First Level"],
                            },
                        ],
                    },
                    {
                        "pdf_page": 68,
                        "printed_page": 67,
                        "blocks": [
                            {"id": "p-68:b1", "role": "header", "content": "Magic Missile (Evocation)", "breadcrumb": ["MAGIC-USER SPELLS"]},
                            {"id": "p-68:b2", "role": "property_list", "content": "**Level:** 1\n**Range:** 6'' + 1''/level\n**Casting Time:** 1 segment", "structured_kv": {"Level": "1"}, "breadcrumb": ["MAGIC-USER SPELLS"]},
                            {"id": "p-68:b3", "role": "paragraph", "content": "Explanation/Description: Use of the magic missile spell creates unerring arcane bolts inflicting 1d4+1 force damage.", "breadcrumb": ["MAGIC-USER SPELLS"]},
                        ],
                    },
                    {
                        "pdf_page": 103,
                        "printed_page": 102,
                        "blocks": [
                            {"id": "p-103:b1", "role": "header", "content": "Missile Discharge", "breadcrumb": ["COMBAT"]},
                            {"id": "p-103:b2", "role": "paragraph", "content": "Longbows, crossbows, and thrown javelins use firing rate and windage modifiers outdoors.", "breadcrumb": ["COMBAT"]},
                        ],
                    },
                ],
            }
            kb.index_book(book_json, {})

            # Verify zero hardcoded exclusions in chat_intent!
            ia = analyze_chat_intent("what are the level 1 cleric spells")
            self.assertEqual(ia["excluded_classes"], [])

            # Turn 1: Level 1 Cleric Spells -> learned DISJOINT_SIBLING inhibits Magic-User & Druid!
            llm = _StubChatLLM(reply="1st Level Cleric Spells: Bless, Command, Cure Light Wounds [PH p. 40].")
            res1 = run_rules_chat_turn(
                messages=[{"role": "user", "content": "what are the level 1 cleric spells"}],
                kb=kb,
                workspace_dir=ws,
                llm_client=llm,
                book_ids=["ph"],
            )
            self.assertEqual(res1["strategy_used"], "heat_chunks")
            g1 = res1["graph_5w1h_stats"]
            self.assertIn("magic_user", g1["learned_inhibited_siblings"])
            self.assertIn("druid", g1["learned_inhibited_siblings"])
            self.assertGreaterEqual(g1["sibling_cooled"], 1)
            sent_prompt_1 = llm.prompts[-1]
            self.assertIn("Cure Light Wounds", sent_prompt_1)
            self.assertNotIn("Burning Hands", sent_prompt_1)
            self.assertNotIn("Entangle", sent_prompt_1)

            # Turn 2: Magic Missile -> CONTRASTS_WITH suppresses Missile Discharge!
            res2 = run_rules_chat_turn(
                messages=[{"role": "user", "content": "tell me about magic missile"}],
                kb=kb,
                workspace_dir=ws,
                llm_client=llm,
                book_ids=["ph"],
            )
            self.assertEqual(res2["strategy_used"], "heat_chunks")
            self.assertGreaterEqual(res2["graph_5w1h_stats"]["homonym_inhibited"], 1)
            sent_prompt_2 = llm.prompts[-1]
            self.assertIn("1d4+1", sent_prompt_2)
            self.assertNotIn("Longbows, crossbows", sent_prompt_2)


if __name__ == "__main__":
    unittest.main()
