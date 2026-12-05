"""
Comprehensive Test Suite for ADR-017:
Adaptive Model-Sticky LLM Worker Pool & Opt-In "Phone a Friend" Overflow (`src/llm_pool.py`).

Zero-network, deterministic proof covering:
  1. Anti-thrash spillover: when `lan_9` has `olmocr2` pinned for OCR, interactive chat routes
     to idle `localhost` (`gemma3:12b`) with 0 VRAM swaps (`swaps_avoided >= 1`).
  2. Same-model interactive preemption: `P0_INTERACTIVE` jumps ahead of queued `P2_BATCH`
     work on `lan_9` when `gemma4:latest` is already hot (`preemptions >= 1`, `model_swaps == 0`).
  3. Vector-first reservation on `localhost`: `reserve_embed_slot()` dedicates `localhost` to
     embeddings, routing LLM work to `lan_9` (or opt-in `phone_a_friend` if `lan_9` is thrashing).
  4. Opt-in `PhoneAFriendWorker` guardrails: disabled without key, outbound secret redaction,
     hourly budget cap, and HTTP 429 circuit breaker cooldown.
  5. Transparent failover when primary Ollama lane throws a network error.
  6. `PoolOllamaAdapter` drop-in compatibility (`intent_router` auto-detection + `last_route`).
  7. FastAPI `GET /api/pool/status` endpoint contract.
"""

from __future__ import annotations

import threading
import time
import unittest
from typing import Any

from src.llm_pool import (
    PRIORITY_BATCH,
    PRIORITY_INTERACTIVE,
    AdaptiveLLMPool,
    OllamaWorkerLane,
    PhoneAFriendWorker,
    PoolOllamaAdapter,
)


class _StubOllamaClient:
    def __init__(
        self,
        *,
        models: set[str],
        reply_prefix: str = "OK",
        delay_s: float = 0.0,
        fail: bool = False,
    ):
        self._available_models = set(models)
        self.reply_prefix = reply_prefix
        self.delay_s = delay_s
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    def is_reachable(self) -> bool:
        return True

    def chat(self, model: str, prompt: str, **kwargs: Any) -> str:
        self.calls.append({"model": model, "prompt": prompt, "ts": time.perf_counter()})
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        if self.fail:
            raise ConnectionError("Simulated LAN timeout")
        return f"{self.reply_prefix}({model}): {prompt[:24]}"


class _FakeHTTPResp:
    def __init__(self, status_code: int = 200, text_out: str = "Gemini overflow reply"):
        self.status_code = status_code
        self._text = text_out

    def json(self) -> dict[str, Any]:
        return {"candidates": [{"content": {"parts": [{"text": self._text}]}}]}


class TestAdaptiveLLMPool(unittest.TestCase):
    def _make_pool(
        self,
        *,
        lan_client: Any = None,
        loc_client: Any = None,
        lan_loaded: set[str] | None = None,
        loc_loaded: set[str] | None = None,
        paf: PhoneAFriendWorker | None = None,
    ) -> AdaptiveLLMPool:
        lan_models = {"gemma4:latest", "richardyoung/olmocr2:7b-q8", "qwen3-vl:8b"}
        loc_models = {"nomic-embed-text:latest", "gemma3:12b", "gemma2:2b", "qwen3-vl:8b"}
        lan = OllamaWorkerLane(
            name="lan_9",
            base_url="http://192.168.0.9:11434",
            client=lan_client or _StubOllamaClient(models=lan_models, reply_prefix="LAN"),
            available_models=lan_models,
            loaded_models=lan_loaded or set(),
            probe_ps=False,
        )
        loc = OllamaWorkerLane(
            name="localhost",
            base_url="http://127.0.0.1:11434",
            client=loc_client or _StubOllamaClient(models=loc_models, reply_prefix="LOCAL"),
            available_models=loc_models,
            loaded_models=loc_loaded or {"nomic-embed-text:latest"},
            probe_ps=False,
        )
        return AdaptiveLLMPool(
            lan_lane=lan,
            local_lane=loc,
            phone_a_friend=paf or PhoneAFriendWorker(api_key="", enabled=False),
        )

    def test_01_anti_thrash_spillover_avoids_evicting_pinned_ocr_model_on_lan9(self):
        pool = self._make_pool(lan_loaded={"richardyoung/olmocr2:7b-q8"})

        # Pin `olmocr2` on `lan_9` (simulating an active batch OCR job!)
        with pool.pin_batch_model("lan_9", "richardyoung/olmocr2:7b-q8"):
            res = pool.chat(
                "What are the level 1 cleric spells?",
                task_kind="chat_synthesis",
                preferred_model="gemma4:latest",
                priority=PRIORITY_INTERACTIVE,
            )

        # Interactive chat MUST spill over to idle `localhost` (`gemma3:12b`) instead of evicting `olmocr2`!
        self.assertEqual(res["lane"], "localhost")
        self.assertEqual(res["model"], "gemma3:12b")
        self.assertTrue(res["swap_avoided"])
        self.assertEqual(pool.swaps_avoided, 1)
        self.assertEqual(pool.lan_lane.model_swaps, 0)

    def test_02_same_model_interactive_preempts_queued_batch_work_with_zero_swaps(self):
        lan_cli = _StubOllamaClient(models={"gemma4:latest"}, reply_prefix="LAN", delay_s=0.06)
        pool = self._make_pool(lan_client=lan_cli, lan_loaded={"gemma4:latest"})

        order: list[str] = []
        order_lock = threading.Lock()

        def _run_job(label: str, prio: int):
            with pool.lan_lane.acquire_slot(priority=prio, model_name="gemma4:latest"):
                time.sleep(0.05)
                with order_lock:
                    order.append(label)

        # Start 1 running batch job + 2 queued batch jobs, then inject 1 interactive P0 job!
        t_running = threading.Thread(target=_run_job, args=("batch_0_running", PRIORITY_BATCH))
        t_b1 = threading.Thread(target=_run_job, args=("batch_1_queued", PRIORITY_BATCH))
        t_b2 = threading.Thread(target=_run_job, args=("batch_2_queued", PRIORITY_BATCH))
        t_p0 = threading.Thread(target=_run_job, args=("interactive_P0", PRIORITY_INTERACTIVE))

        t_running.start()
        time.sleep(0.012)
        t_b1.start()
        t_b2.start()
        time.sleep(0.012)
        t_p0.start()

        for t in (t_running, t_b1, t_b2, t_p0):
            t.join(timeout=3.0)

        self.assertEqual(order[0], "batch_0_running")
        # Interactive P0 MUST jump ahead of both waiting batch jobs!
        self.assertEqual(order[1], "interactive_P0")
        self.assertGreaterEqual(pool.lan_lane.preemptions, 1)
        self.assertEqual(pool.lan_lane.model_swaps, 0)

    def test_03_vector_first_reservation_yields_localhost_and_spills_to_phone_a_friend_when_both_busy(self):
        sent_payloads: list[dict[str, Any]] = []

        def _fake_post(url: str, json: dict[str, Any], timeout: float):
            sent_payloads.append({"url": url, "json": json})
            return _FakeHTTPResp(200, "Gemini tactical answer [PH p. 41]")

        paf = PhoneAFriendWorker(
            api_key="AIzaTestFakeKey12345678901234567890",
            enabled=True,
            model="gemini-2.5-flash",
            http_post_fn=_fake_post,
        )
        pool = self._make_pool(lan_loaded={"gemma4:latest"}, paf=paf)

        # Case A: Localhost is embedding vectors -> chat stays on `lan_9` (never crowds localhost!)
        with pool.reserve_embed_slot():
            r_lan = pool.chat("Explain surprise segments", task_kind="chat_synthesis", priority=PRIORITY_INTERACTIVE)
        self.assertEqual(r_lan["lane"], "lan_9")
        self.assertEqual(len(sent_payloads), 0)

        # Case B: `lan_9` has `olmocr2` pinned AND `localhost` is busy embedding vectors -> Phone a Friend catches overflow!
        with pool.pin_batch_model("lan_9", "richardyoung/olmocr2:7b-q8"), pool.reserve_embed_slot():
            r_cloud = pool.chat("Explain surprise segments", task_kind="chat_synthesis", priority=PRIORITY_INTERACTIVE)
        self.assertEqual(r_cloud["lane"], "phone_a_friend")
        self.assertEqual(r_cloud["model"], "gemini-2.5-flash")
        self.assertIn("Gemini tactical answer", r_cloud["text"])
        self.assertEqual(pool.cloud_overflows, 1)

    def test_04_phone_a_friend_opt_in_secret_redaction_hourly_cap_and_circuit_breaker(self):
        # 1. Disabled by default when no key
        paf_off = PhoneAFriendWorker(api_key="", enabled=False)
        ok, reason = paf_off.is_available()
        self.assertFalse(ok)
        self.assertEqual(reason, "disabled")

        # 2. Secret redaction + hourly cap enforcement (cap=2)
        captured: list[str] = []

        def _ok_post(url: str, json: dict[str, Any], timeout: float):
            captured.append(json["contents"][0]["parts"][0]["text"])
            return _FakeHTTPResp(200, "Redacted OK")

        paf = PhoneAFriendWorker(
            api_key="AIzaTestFakeKey12345678901234567890",
            enabled=True,
            max_calls_per_hour=2,
            http_post_fn=_ok_post,
        )
        paf.chat("My secret key is AIzaRealLeak12345678901234567890 and sk-supersecret12345678901234")
        self.assertNotIn("AIzaRealLeak", captured[0])
        self.assertNotIn("sk-supersecret", captured[0])
        self.assertIn("[REDACTED]", captured[0])

        paf.chat("Second allowed call")
        ok2, reason2 = paf.is_available()
        self.assertFalse(ok2)
        self.assertIn("hourly_cap_reached", reason2)

        # 3. HTTP 429 trips circuit breaker immediately
        paf_429 = PhoneAFriendWorker(
            api_key="AIzaTestFakeKey12345678901234567890",
            enabled=True,
            cooldown_sec=60.0,
            http_post_fn=lambda url, json, timeout: _FakeHTTPResp(429, "Quota exceeded"),
        )
        with self.assertRaises(RuntimeError):
            paf_429.chat("Trigger 429")
        ok_cd, reason_cd = paf_429.is_available()
        self.assertFalse(ok_cd)
        self.assertIn("circuit_cooldown", reason_cd)

    def test_05_automatic_failover_when_primary_lane_errors(self):
        failing_lan = _StubOllamaClient(models={"gemma4:latest"}, fail=True)
        pool = self._make_pool(lan_client=failing_lan, lan_loaded={"gemma4:latest"})

        res = pool.chat("Tell me about Fireball", task_kind="chat_synthesis")
        self.assertEqual(res["lane"], "localhost")
        self.assertEqual(res["reason"], "failover_alt_ollama")
        self.assertIn("LOCAL(", res["text"])

    def test_06_pool_ollama_adapter_routes_tiny_json_as_intent_router_and_exposes_last_route(self):
        pool = self._make_pool(lan_loaded={"richardyoung/olmocr2:7b-q8"})
        adapter = PoolOllamaAdapter(pool, task_kind="chat_synthesis", priority=PRIORITY_INTERACTIVE)

        with pool.pin_batch_model("lan_9", "richardyoung/olmocr2:7b-q8"):
            out = adapter.chat(
                "gemma4:latest",
                "Extract 5W+1H JSON",
                num_predict=200,
                json_mode=True,
                think=False,
            )
        self.assertIn("gemma2:2b", out)  # Small fast local model chosen for JSON intent_router!
        self.assertIsNotNone(adapter.last_route)
        self.assertEqual(adapter.last_route["lane"], "localhost")
        self.assertEqual(adapter.last_route["model"], "gemma2:2b")
        self.assertTrue(adapter.last_route["swap_avoided"])

    def test_07_pool_status_api_endpoint_contract(self):
        from fastapi.testclient import TestClient
        import server

        client = TestClient(server.app)
        resp = client.get("/api/pool/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["ok"])
        lanes = data["pool"]["lanes"]
        self.assertIn("lan_9", lanes)
        self.assertIn("localhost", lanes)
        self.assertIn("phone_a_friend", lanes)


if __name__ == "__main__":
    unittest.main()
