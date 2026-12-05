"""
Adaptive Model-Sticky LLM Worker Pool & Opt-In "Phone a Friend" Overflow (`src/llm_pool.py`, ADR-017).

Prevents VRAM thrashing across heterogeneous hosts while utilizing idle compute:
  1. **LAN GPU (`lan_9`, `192.168.0.9:11434`):** Primary heavy VLM/LLM box (`gemma4:latest`,
     `olmocr2:7b-q8`, `qwen3-vl:8b`, `qwen2.5-coder:latest`).
  2. **Localhost (`localhost`, `127.0.0.1:11434`):** Vector-first host (`nomic-embed-text:latest`),
     automatically lending its worker slot to interactive chat, 5W+1H intent routing, or parallel
     batch work (`gemma3:12b`, `gemma2:2b`, `qwen3-vl:8b`) whenever no vector batch is queued!
  3. **Opt-In "Phone a Friend" (`phone_a_friend`, Gemini API):** Strictly opt-in overflow valve
     modeled on `d:/arlene/agi_prototype/core/phone_a_friend.py` — disabled unless
     `GEMINI_API_KEY` + `PHONE_A_FRIEND_ENABLED=true`, guarded by sliding hourly budget cap,
     cooldown circuit breaker on 429/5xx, and outbound secret redaction.

Scheduling Rules:
  - Priority lanes: `PRIORITY_INTERACTIVE (0) < PRIORITY_EMBED (1) < PRIORITY_BATCH (2)`.
  - **Same-model preemption:** `P0_INTERACTIVE` jumps ahead of waiting `P2_BATCH` work on a
    worker whose hot model already matches (0s VRAM swap!).
  - **Anti-thrash spillover:** If `lan_9` has another model pinned (e.g. `olmocr2` during OCR),
    `P0_INTERACTIVE` chat spills over to idle `localhost` (`gemma3:12b` / `gemma2:2b`) or
    opt-in `phone_a_friend` instead of evicting VRAM!
  - **Vector-first reservation:** While `reserve_embed_slot()` is held on `localhost`, non-embed
    LLM work yields `localhost` immediately so indexing never contends with 12B weights.
"""

from __future__ import annotations

import contextlib
import heapq
import itertools
import os
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Iterator, Optional

import requests

from src.book_cursor import OllamaClient

PRIORITY_INTERACTIVE = 0
PRIORITY_EMBED = 1
PRIORITY_BATCH = 2

DEFAULT_LAN_URL = os.environ.get("GYGAIX_OLLAMA_URL", "http://192.168.0.9:11434")
DEFAULT_LOCAL_URL = os.environ.get("GYGAIX_EMBED_URL", "http://127.0.0.1:11434")

# Preferred models per (host_role, task_kind) — resolved dynamically against each host's `/api/tags`!
_MODEL_PREFERENCES: dict[tuple[str, str], list[str]] = {
    ("lan_9", "chat_synthesis"): ["gemma4:latest", "gemma3:12b", "qwen2.5-coder:latest"],
    ("lan_9", "intent_router"): ["gemma4:latest", "qwen2.5-coder:latest"],
    ("lan_9", "summarize"): ["gemma4:latest", "qwen2.5-coder:latest"],
    ("lan_9", "qa_vision"): ["gemma4:latest", "qwen3-vl:8b"],
    ("lan_9", "ocr_vlm"): ["richardyoung/olmocr2:7b-q8", "qwen3-vl:8b", "gemma4:latest"],
    ("localhost", "chat_synthesis"): ["gemma3:12b", "gemma4:latest", "qwen2.5-coder:7b", "llama3-chatqa:latest", "gemma2:2b"],
    ("localhost", "intent_router"): ["gemma2:2b", "gemma3:12b", "qwen2.5-coder:7b"],
    ("localhost", "summarize"): ["gemma3:12b", "qwen2.5-coder:7b", "gemma2:2b"],
    ("localhost", "qa_vision"): ["qwen3-vl:8b", "qwen3-vl:4b", "qwen2.5vl:7b"],
    ("localhost", "ocr_vlm"): ["qwen3-vl:8b", "qwen2.5vl:7b", "deepseek-ocr:latest"],
}

_SENSITIVE_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"AQ\.[A-Za-z0-9_\-]{16,}"),
    re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),
)


def _load_dotenv_if_present() -> None:
    try:
        from dotenv import load_dotenv  # type: ignore

        root_env = Path(__file__).resolve().parent.parent / ".env"
        if root_env.exists():
            load_dotenv(dotenv_path=root_env, override=False)
    except Exception:
        # Minimal built-in `.env` fallback if python-dotenv isn't installed
        root_env = Path(__file__).resolve().parent.parent / ".env"
        if root_env.exists():
            try:
                for raw in root_env.read_text(encoding="utf-8").splitlines():
                    ln = raw.strip()
                    if not ln or ln.startswith("#") or "=" not in ln:
                        continue
                    k, v = ln.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k and k not in os.environ:
                        os.environ[k] = v
            except Exception:
                pass


def _redact_secrets(text: str, max_chars: int = 36000) -> str:
    clean = str(text or "")
    for pat in _SENSITIVE_PATTERNS:
        clean = pat.sub("[REDACTED]", clean)
    if len(clean) > max_chars:
        half = max_chars // 2
        clean = clean[:half] + f"\n... [trimmed {len(clean) - max_chars} chars] ...\n" + clean[-half:]
    return clean


def _model_family(name: Optional[str]) -> str:
    return (name or "").strip().lower().split(":")[0]


# ======================================================================
# 1. Opt-In "Phone a Friend" Gemini Overflow Worker
# ======================================================================
class PhoneAFriendWorker:
    """
    Strictly opt-in Gemini API overflow worker (zero hard dependency).
    Guarded by hourly call cap, cooldown circuit breaker (429/402/5xx), and secret redaction.
    """

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        enabled: Optional[bool] = None,
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        max_calls_per_hour: Optional[int] = None,
        cooldown_sec: Optional[float] = None,
        timeout_sec: float = 30.0,
        http_post_fn: Optional[Any] = None,
    ):
        _load_dotenv_if_present()
        self.api_key = (
            api_key
            if api_key is not None
            else (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "")
        ).strip()
        if enabled is None:
            raw_en = os.environ.get("PHONE_A_FRIEND_ENABLED", "false").strip().lower()
            self.enabled = raw_en in {"1", "true", "yes", "on"}
        else:
            self.enabled = bool(enabled)

        self.model = (model or os.environ.get("PHONE_A_FRIEND_MODEL") or "gemini-2.5-flash").strip()
        self.fallback_model = (
            fallback_model or os.environ.get("PHONE_A_FRIEND_FALLBACK_MODEL") or "gemini-flash-latest"
        ).strip()
        self.max_calls_per_hour = max(
            1,
            int(max_calls_per_hour if max_calls_per_hour is not None else os.environ.get("PHONE_A_FRIEND_MAX_CALLS_PER_HOUR", "15")),
        )
        self.cooldown_sec = max(
            5.0,
            float(cooldown_sec if cooldown_sec is not None else os.environ.get("PHONE_A_FRIEND_COOLDOWN_SEC", "300")),
        )
        self.timeout_sec = max(5.0, float(timeout_sec))
        self._http_post = http_post_fn or requests.post

        self._lock = threading.Lock()
        self._call_timestamps: deque[float] = deque(maxlen=128)
        self._circuit_open_until: float = 0.0
        self._last_error: str = ""
        self.total_calls: int = 0
        self.total_successes: int = 0

    def _prune_old(self, now: float) -> None:
        cutoff = now - 3600.0
        while self._call_timestamps and self._call_timestamps[0] < cutoff:
            self._call_timestamps.popleft()

    def is_available(self) -> tuple[bool, str]:
        with self._lock:
            if not self.enabled:
                return False, "disabled"
            if not self.api_key:
                return False, "no_api_key"
            now = time.time()
            if now < self._circuit_open_until:
                return False, f"circuit_cooldown ({int(self._circuit_open_until - now)}s)"
            self._prune_old(now)
            if len(self._call_timestamps) >= self.max_calls_per_hour:
                return False, f"hourly_cap_reached ({len(self._call_timestamps)}/{self.max_calls_per_hour})"
            return True, "ready"

    def _trip_circuit(self, reason: str, multiplier: float = 1.0) -> None:
        with self._lock:
            self._last_error = reason[:180]
            self._circuit_open_until = time.time() + (self.cooldown_sec * max(0.2, multiplier))

    def status(self) -> dict[str, Any]:
        avail, reason = self.is_available()
        with self._lock:
            now = time.time()
            self._prune_old(now)
            cd = max(0, int(self._circuit_open_until - now)) if now < self._circuit_open_until else 0
            return {
                "enabled": self.enabled,
                "configured": bool(self.api_key),
                "available": avail,
                "reason": reason,
                "model": self.model,
                "fallback_model": self.fallback_model,
                "calls_this_hour": len(self._call_timestamps),
                "max_calls_per_hour": self.max_calls_per_hour,
                "cooldown_remaining_sec": cd,
                "total_calls": self.total_calls,
                "total_successes": self.total_successes,
                "last_error": self._last_error,
            }

    def chat(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        images_b64: Optional[list[str]] = None,
        temperature: float = 0.15,
        num_predict: int = 1400,
        json_mode: bool = False,
    ) -> tuple[str, str]:
        """Executes a guarded Gemini generateContent call; returns `(reply_text, model_used)`."""
        avail, reason = self.is_available()
        if not avail:
            raise RuntimeError(f"PhoneAFriend unavailable: {reason}")

        with self._lock:
            self._call_timestamps.append(time.time())
            self.total_calls += 1

        clean_prompt = _redact_secrets(prompt)
        parts: list[dict[str, Any]] = [{"text": clean_prompt}]
        for b64 in (images_b64 or []):
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})

        gen_cfg: dict[str, Any] = {
            "temperature": float(temperature),
            "maxOutputTokens": max(256, int(num_predict)),
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": _redact_secrets(system, max_chars=8000)}]}

        models_to_try = [self.model] + ([self.fallback_model] if self.fallback_model and self.fallback_model != self.model else [])
        last_err = ""
        for m_name in models_to_try:
            url = f"{self.BASE_URL}/{m_name}:generateContent?key={self.api_key}"
            try:
                resp = self._http_post(url, json=payload, timeout=self.timeout_sec)
                status = int(getattr(resp, "status_code", 500))
                if status == 404 and m_name != models_to_try[-1]:
                    last_err = f"404 model {m_name}"
                    continue
                if status in (402, 429):
                    self._trip_circuit(f"HTTP {status} rate/quota limit", multiplier=1.0)
                    raise RuntimeError(f"PhoneAFriend HTTP {status}")
                if status >= 500 or status in (401, 403):
                    self._trip_circuit(f"HTTP {status}", multiplier=0.5 if status >= 500 else 2.0)
                    raise RuntimeError(f"PhoneAFriend HTTP {status}")
                data = resp.json()
                cands = data.get("candidates") or []
                cand0 = cands[0] if cands else {}
                out_parts = ((cand0.get("content") or {}).get("parts") or [])
                chunks = [str(p.get("text") or "") for p in out_parts if isinstance(p, dict) and p.get("thought") is not True and p.get("text")]
                text_out = "\n".join(chunks).strip()
                with self._lock:
                    self.total_successes += 1
                return text_out, m_name
            except RuntimeError:
                raise
            except Exception as exc:
                last_err = str(exc)
                self._trip_circuit(f"request_error: {last_err}", multiplier=0.35)
                raise RuntimeError(f"PhoneAFriend error: {last_err}") from exc

        raise RuntimeError(f"PhoneAFriend failed: {last_err}")


# ======================================================================
# 2. Ollama Worker Lane with Priority Queue & Model-Sticky State
# ======================================================================
class OllamaWorkerLane:
    """
    Represents one Ollama host (`lan_9` or `localhost`) with priority-ordered slot acquisition,
    cached `/api/tags` & `/api/ps` awareness, and vector-first reservation support.
    """

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        client: Optional[Any] = None,
        max_concurrency: int = 1,
        available_models: Optional[set[str]] = None,
        loaded_models: Optional[set[str]] = None,
        probe_ps: bool = True,
    ):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.client = client or OllamaClient(self.base_url, timeout_s=240)
        self.max_concurrency = max(1, int(max_concurrency))
        self._probe_ps = probe_ps

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._wait_heap: list[tuple[int, int]] = []
        self._seq = itertools.count()

        self.in_flight: int = 0
        self.active_model: Optional[str] = None
        self.active_priority: Optional[int] = None
        self.pinned_batch_model: Optional[str] = None
        self.embed_pending: int = 0

        self._available_models: Optional[set[str]] = set(available_models) if available_models is not None else None
        self._loaded_models: set[str] = set(loaded_models or set())
        self._last_tags_ts: float = time.time() if available_models is not None else 0.0
        self._last_ps_ts: float = time.time() if loaded_models is not None else 0.0
        self._reachable: Optional[bool] = True if available_models is not None else None

        self.total_calls: int = 0
        self.preemptions: int = 0
        self.model_swaps: int = 0

    def refresh_models(self, force: bool = False) -> bool:
        now = time.time()
        with self._lock:
            if not force and self._reachable is not None and (now - self._last_tags_ts) < 60.0:
                return bool(self._reachable)
        ok = False
        avail: set[str] = set()
        try:
            if hasattr(self.client, "is_reachable") and self.client.is_reachable():
                ok = True
                avail = set(getattr(self.client, "_available_models", None) or set())
        except Exception:
            ok = False
        with self._lock:
            self._reachable = ok
            if ok and avail:
                self._available_models = avail
            self._last_tags_ts = time.time()
            return ok

    def refresh_loaded_models(self, force: bool = False) -> set[str]:
        now = time.time()
        with self._lock:
            if not self._probe_ps or (not force and (now - self._last_ps_ts) < 4.0):
                return set(self._loaded_models)
        found: set[str] = set()
        try:
            r = requests.get(f"{self.base_url}/api/ps", timeout=1.5)
            if r.status_code == 200:
                for m in r.json().get("models") or []:
                    if m.get("name"):
                        found.add(str(m["name"]))
        except Exception:
            pass
        with self._lock:
            self._loaded_models = found
            self._last_ps_ts = time.time()
            return set(self._loaded_models)

    def resolve_model_for(self, task_kind: str, preferred_model: Optional[str] = None) -> Optional[str]:
        if not self.refresh_models():
            return None
        with self._lock:
            avail = set(self._available_models or set())
        if not avail:
            return preferred_model

        candidates: list[str] = []
        if preferred_model:
            candidates.append(preferred_model)
        candidates.extend(_MODEL_PREFERENCES.get((self.name, task_kind), []))
        # Avoid ever routing text/chat onto an embedding-only model
        for cand in candidates:
            if cand in avail:
                return cand
            fam = _model_family(cand)
            for a in avail:
                if _model_family(a) == fam:
                    return a
        return None

    def is_model_hot(self, model_name: str) -> bool:
        fam = _model_family(model_name)
        loaded = self.refresh_loaded_models()
        with self._lock:
            if self.pinned_batch_model:
                return _model_family(self.pinned_batch_model) == fam
            if self.active_model and _model_family(self.active_model) == fam:
                return True
            return any(_model_family(m) == fam for m in loaded)

    def has_conflicting_hot_model(self, model_name: str) -> bool:
        fam = _model_family(model_name)
        loaded = self.refresh_loaded_models()
        with self._lock:
            if self.pinned_batch_model and _model_family(self.pinned_batch_model) != fam:
                return True
            if self.in_flight > 0 and self.active_model and _model_family(self.active_model) != fam:
                return True
            # Ignore tiny resident embedder (`nomic-embed-text`) as a conflict!
            heavy_loaded = [m for m in loaded if "embed" not in m.lower()]
            if heavy_loaded and not any(_model_family(m) == fam for m in heavy_loaded):
                return True
            return False

    @contextlib.contextmanager
    def acquire_slot(self, *, priority: int, model_name: str) -> Iterator[None]:
        """Priority-ordered worker lock: P0_INTERACTIVE wakes ahead of queued P2_BATCH work!"""
        ticket = (int(priority), next(self._seq))
        with self._cond:
            heapq.heappush(self._wait_heap, ticket)
            # Track preemption if a higher-priority request jumps ahead of waiting batch work
            if priority == PRIORITY_INTERACTIVE and any(p > PRIORITY_INTERACTIVE for p, _ in self._wait_heap):
                self.preemptions += 1
            while self.in_flight >= self.max_concurrency or self._wait_heap[0] != ticket:
                self._cond.wait()
            heapq.heappop(self._wait_heap)
            prev_fam = _model_family(self.active_model)
            new_fam = _model_family(model_name)
            if prev_fam and new_fam and prev_fam != new_fam and "embed" not in new_fam:
                self.model_swaps += 1
            self.in_flight += 1
            self.active_model = model_name
            self.active_priority = priority
            self._loaded_models.add(model_name)
            self.total_calls += 1
        try:
            yield
        finally:
            with self._cond:
                self.in_flight = max(0, self.in_flight - 1)
                if self.in_flight == 0:
                    self.active_priority = None
                self._cond.notify_all()

    def queue_depth(self) -> int:
        with self._lock:
            return len(self._wait_heap)

    def status(self) -> dict[str, Any]:
        loaded = sorted(self.refresh_loaded_models())
        with self._lock:
            return {
                "name": self.name,
                "base_url": self.base_url,
                "reachable": self._reachable,
                "in_flight": self.in_flight,
                "queue_depth": len(self._wait_heap),
                "embed_pending": self.embed_pending,
                "active_model": self.active_model,
                "pinned_batch_model": self.pinned_batch_model,
                "loaded_models": loaded,
                "available_models_count": len(self._available_models or set()),
                "total_calls": self.total_calls,
                "preemptions": self.preemptions,
                "model_swaps": self.model_swaps,
            }


# ======================================================================
# 3. Adaptive Model-Sticky Worker Pool Coordinator
# ======================================================================
class AdaptiveLLMPool:
    """
    Coordinates `lan_9`, `localhost`, and optional `phone_a_friend` Gemini overflow.
    Minimizes VRAM swaps, prioritizes vectors on `localhost`, and lets interactive chat
    preempt same-model batch work or spill over cleanly to idle compute!
    """

    def __init__(
        self,
        *,
        lan_url: str = DEFAULT_LAN_URL,
        local_url: str = DEFAULT_LOCAL_URL,
        lan_lane: Optional[OllamaWorkerLane] = None,
        local_lane: Optional[OllamaWorkerLane] = None,
        phone_a_friend: Optional[PhoneAFriendWorker] = None,
    ):
        self.lan_lane = lan_lane or OllamaWorkerLane(name="lan_9", base_url=lan_url)
        self.local_lane = local_lane or OllamaWorkerLane(name="localhost", base_url=local_url)
        self.phone_a_friend = phone_a_friend or PhoneAFriendWorker()

        self._lock = threading.Lock()
        self.swaps_avoided: int = 0
        self.cloud_overflows: int = 0
        self.recent_routes: deque[dict[str, Any]] = deque(maxlen=25)

    @contextlib.contextmanager
    def reserve_embed_slot(self) -> Iterator[None]:
        """Marks `localhost` as actively serving vectors so non-embed LLM tasks yield immediately."""
        with self.local_lane._lock:
            self.local_lane.embed_pending += 1
        try:
            yield
        finally:
            with self.local_lane._lock:
                self.local_lane.embed_pending = max(0, self.local_lane.embed_pending - 1)

    @contextlib.contextmanager
    def pin_batch_model(self, lane_name: str, model_name: str) -> Iterator[None]:
        """Pins a batch model on a lane (e.g. `olmocr2` on `lan_9`) so interactive tasks spill cleanly instead of thrashing VRAM."""
        lane = self.lan_lane if lane_name == "lan_9" else self.local_lane
        with lane._lock:
            prev = lane.pinned_batch_model
            lane.pinned_batch_model = model_name
        try:
            yield
        finally:
            with lane._lock:
                lane.pinned_batch_model = prev

    def _score_ollama_lane(
        self,
        lane: OllamaWorkerLane,
        *,
        task_kind: str,
        preferred_model: Optional[str],
        priority: int,
    ) -> Optional[tuple[float, str, bool]]:
        """
        Scores `(lane, task_kind)` considering model stickiness, anti-thrash swap avoidance,
        queue congestion, and localhost vector reservation.
        Returns `(score, resolved_model, would_swap)` or `None` if lane cannot run task.
        """
        resolved = lane.resolve_model_for(task_kind, preferred_model=preferred_model if lane.name == "lan_9" else None)
        if not resolved:
            return None

        # Base host capability affinity
        score = 1.2 if lane.name == "lan_9" else 0.85
        if task_kind == "intent_router" and lane.name == "localhost":
            score = 1.05  # Fast local `gemma2:2b` / `gemma3:12b` is great for intent!

        hot = lane.is_model_hot(resolved)
        conflict = lane.has_conflicting_hot_model(resolved)

        if hot:
            score += 1.6  # Huge stickiness bonus: 0s VRAM swap!
        elif conflict:
            # Strong anti-thrash penalty — especially if another model is actively running or batch-pinned!
            score -= 2.8 if (lane.in_flight > 0 or lane.pinned_batch_model) else 0.9

        # Congestion penalty (interactive P0 can preempt same-model P2 queue, so only penalize active in_flight!)
        q_depth = lane.queue_depth()
        score -= 0.95 * lane.in_flight
        if priority > PRIORITY_INTERACTIVE:
            score -= 0.70 * q_depth
        else:
            # Even for P0, penalize if a conflicting model is queued/running
            if conflict:
                score -= 0.60 * q_depth

        # Vector-First Reservation on localhost!
        if lane.name == "localhost" and lane.embed_pending > 0:
            score -= 5.0

        return round(score, 3), resolved, bool(conflict and not hot)

    def select_route(
        self,
        *,
        task_kind: str = "chat_synthesis",
        preferred_model: Optional[str] = None,
        priority: int = PRIORITY_INTERACTIVE,
        allow_phone_a_friend: bool = True,
        prefer_cloud: bool = False,
        requires_vision: bool = False,
    ) -> dict[str, Any]:
        """Determines the optimal worker lane (`lan_9`, `localhost`, or `phone_a_friend`)."""
        paf_ok, paf_reason = self.phone_a_friend.is_available() if allow_phone_a_friend else (False, "disallowed")

        if prefer_cloud and paf_ok:
            return {
                "lane": "phone_a_friend",
                "model": self.phone_a_friend.model,
                "score": 9.9,
                "swap_avoided": False,
                "reason": "explicit_cloud_preference",
            }

        lan_eval = self._score_ollama_lane(
            self.lan_lane, task_kind=task_kind, preferred_model=preferred_model, priority=priority
        )
        loc_eval = self._score_ollama_lane(
            self.local_lane, task_kind=task_kind, preferred_model=preferred_model, priority=priority
        )

        candidates: list[tuple[float, str, str, bool]] = []
        if lan_eval is not None:
            candidates.append((lan_eval[0], "lan_9", lan_eval[1], lan_eval[2]))
        if loc_eval is not None:
            candidates.append((loc_eval[0], "localhost", loc_eval[1], loc_eval[2]))
        candidates.sort(key=lambda x: -x[0])

        # Cloud overflow triggers ONLY when all local/LAN lanes are missing OR heavily congested/thrashing (score < -0.5)
        if paf_ok and (not candidates or candidates[0][0] < -0.5):
            return {
                "lane": "phone_a_friend",
                "model": self.phone_a_friend.model,
                "score": 0.5,
                "swap_avoided": bool(lan_eval and lan_eval[2]),
                "reason": "local_and_lan_saturated_or_thrashing",
            }

        if not candidates:
            raise RuntimeError(
                f"No available LLM worker for task_kind={task_kind} "
                f"(lan_9={self.lan_lane.base_url}, localhost={self.local_lane.base_url}, paf={paf_reason})"
            )

        best_score, best_lane_name, best_model, would_swap = candidates[0]
        # Did we successfully avoid a VRAM swap on `lan_9` by spilling to `localhost`?
        swap_avoided = bool(best_lane_name == "localhost" and lan_eval is not None and lan_eval[2] and not would_swap)
        return {
            "lane": best_lane_name,
            "model": best_model,
            "score": best_score,
            "swap_avoided": swap_avoided,
            "reason": "anti_thrash_spillover" if swap_avoided else "sticky_optimal",
        }

    def chat(
        self,
        prompt: str,
        *,
        task_kind: str = "chat_synthesis",
        preferred_model: Optional[str] = None,
        priority: int = PRIORITY_INTERACTIVE,
        images_b64: Optional[list[str]] = None,
        system: Optional[str] = None,
        temperature: float = 0.15,
        num_ctx: int = 16384,
        num_predict: int = 1400,
        json_mode: bool = False,
        think: bool = False,
        timeout_s: Optional[int] = None,
        retries: int = 2,
        allow_phone_a_friend: bool = True,
        prefer_cloud: bool = False,
    ) -> dict[str, Any]:
        """Executes a routed LLM call and returns `{"text", "lane", "model", "swap_avoided", "reason", "elapsed_s"}`."""
        t0 = time.perf_counter()
        route = self.select_route(
            task_kind=task_kind,
            preferred_model=preferred_model,
            priority=priority,
            allow_phone_a_friend=allow_phone_a_friend,
            prefer_cloud=prefer_cloud,
            requires_vision=bool(images_b64),
        )
        lane_name = route["lane"]
        model_name = route["model"]
        swap_avoided = bool(route["swap_avoided"])
        reason = route["reason"]

        if swap_avoided:
            with self._lock:
                self.swaps_avoided += 1

        text_out = ""
        used_lane = lane_name
        used_model = model_name

        if lane_name == "phone_a_friend":
            with self._lock:
                self.cloud_overflows += 1
            text_out, used_model = self.phone_a_friend.chat(
                prompt,
                system=system,
                images_b64=images_b64,
                temperature=temperature,
                num_predict=num_predict,
                json_mode=json_mode,
            )
        else:
            lane_obj = self.lan_lane if lane_name == "lan_9" else self.local_lane
            try:
                with lane_obj.acquire_slot(priority=priority, model_name=model_name):
                    text_out = _call_client_chat(
                        lane_obj.client,
                        model_name,
                        prompt,
                        images_b64=images_b64,
                        system=system,
                        temperature=temperature,
                        num_ctx=num_ctx,
                        num_predict=num_predict,
                        json_mode=json_mode,
                        think=think,
                        timeout_s=timeout_s,
                        retries=retries,
                    )
            except Exception:
                # Failover once to the alternate Ollama lane OR Phone-a-Friend if available!
                alt_lane = self.local_lane if lane_name == "lan_9" else self.lan_lane
                alt_model = alt_lane.resolve_model_for(task_kind)
                if alt_model and not (alt_lane.name == "localhost" and alt_lane.embed_pending > 0):
                    used_lane = alt_lane.name
                    used_model = alt_model
                    reason = "failover_alt_ollama"
                    with alt_lane.acquire_slot(priority=priority, model_name=alt_model):
                        text_out = _call_client_chat(
                            alt_lane.client,
                            alt_model,
                            prompt,
                            images_b64=images_b64,
                            system=system,
                            temperature=temperature,
                            num_ctx=num_ctx,
                            num_predict=num_predict,
                            json_mode=json_mode,
                            think=think,
                            timeout_s=timeout_s,
                            retries=1,
                        )
                elif allow_phone_a_friend and self.phone_a_friend.is_available()[0]:
                    used_lane = "phone_a_friend"
                    reason = "failover_phone_a_friend"
                    with self._lock:
                        self.cloud_overflows += 1
                    text_out, used_model = self.phone_a_friend.chat(
                        prompt,
                        system=system,
                        images_b64=images_b64,
                        temperature=temperature,
                        num_predict=num_predict,
                        json_mode=json_mode,
                    )
                else:
                    raise

        dt = round(time.perf_counter() - t0, 2)
        rec = {
            "ts": round(time.time(), 1),
            "task_kind": task_kind,
            "priority": priority,
            "lane": used_lane,
            "model": used_model,
            "swap_avoided": swap_avoided,
            "reason": reason,
            "elapsed_s": dt,
        }
        with self._lock:
            self.recent_routes.append(rec)

        return {
            "text": text_out,
            "lane": used_lane,
            "model": used_model,
            "swap_avoided": swap_avoided,
            "reason": reason,
            "elapsed_s": dt,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            recent = list(self.recent_routes)[-10:]
            swaps_av = self.swaps_avoided
            cloud_ov = self.cloud_overflows
        return {
            "lanes": {
                "lan_9": self.lan_lane.status(),
                "localhost": self.local_lane.status(),
                "phone_a_friend": self.phone_a_friend.status(),
            },
            "swaps_avoided": swaps_av,
            "cloud_overflows": cloud_ov,
            "recent_routes": recent,
        }


def _call_client_chat(client: Any, model: str, prompt: str, **kwargs: Any) -> str:
    """Calls `client.chat(...)` passing only kwargs accepted by the client (supports stubs & OllamaClient)."""
    import inspect

    sig = inspect.signature(client.chat)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    filtered = kwargs if has_var_kw else {k: v for k, v in kwargs.items() if k in sig.parameters}
    return client.chat(model, prompt, **filtered)


# ======================================================================
# 4. Drop-In OllamaClient Adapter for `rules_chat.py` & Engine Tools
# ======================================================================
class PoolOllamaAdapter:
    """
    Drop-in adapter exposing `.is_reachable()`, `.resolve_model()`, `.chat()`, `.stats`,
    and `.last_route` so `run_rules_chat_turn()` and tools get adaptive pool routing
    automatically with zero breaking API changes!
    """

    def __init__(
        self,
        pool: AdaptiveLLMPool,
        *,
        task_kind: str = "chat_synthesis",
        priority: int = PRIORITY_INTERACTIVE,
        allow_phone_a_friend: bool = True,
    ):
        self.pool = pool
        self.task_kind = task_kind
        self.priority = priority
        self.allow_phone_a_friend = allow_phone_a_friend
        self.last_route: Optional[dict[str, Any]] = None
        self.stats: dict[str, Any] = {
            "calls": 0,
            "prompt_tokens": 0,
            "eval_tokens": 0,
            "elapsed_s": 0.0,
        }

    def is_reachable(self) -> bool:
        return bool(
            self.pool.lan_lane.refresh_models()
            or self.pool.local_lane.refresh_models()
            or (self.allow_phone_a_friend and self.pool.phone_a_friend.is_available()[0])
        )

    def resolve_model(self, preferred: str, fallbacks: list[str]) -> str:
        return self.pool.lan_lane.resolve_model_for(self.task_kind, preferred_model=preferred) or preferred

    def chat(
        self,
        model: str,
        prompt: str,
        images_b64: Optional[list[str]] = None,
        system: Optional[str] = None,
        temperature: float = 0.0,
        num_ctx: int = 4096,
        num_predict: int = 1536,
        json_mode: bool = False,
        think: bool = False,
        timeout_s: Optional[int] = None,
        retries: int = 2,
    ) -> str:
        # Automatically treat tiny JSON calls as fast `intent_router` tasks!
        eff_task = "intent_router" if (json_mode and num_predict <= 320) else self.task_kind
        res = self.pool.chat(
            prompt,
            task_kind=eff_task,
            preferred_model=model,
            priority=self.priority,
            images_b64=images_b64,
            system=system,
            temperature=temperature,
            num_ctx=num_ctx,
            num_predict=num_predict,
            json_mode=json_mode,
            think=think,
            timeout_s=timeout_s,
            retries=retries,
            allow_phone_a_friend=self.allow_phone_a_friend,
        )
        self.last_route = {
            "lane": res["lane"],
            "model": res["model"],
            "swap_avoided": res["swap_avoided"],
            "reason": res["reason"],
            "elapsed_s": res["elapsed_s"],
        }
        self.stats["calls"] += 1
        self.stats["prompt_tokens"] += max(1, len(prompt) // 4)
        self.stats["eval_tokens"] += max(1, len(res["text"]) // 4)
        self.stats["elapsed_s"] = round(self.stats["elapsed_s"] + res["elapsed_s"], 2)
        return res["text"]


# Process-wide singleton pool for `server.py` & `Embedder768`
_GLOBAL_POOL: Optional[AdaptiveLLMPool] = None
_GLOBAL_POOL_LOCK = threading.Lock()


def get_global_llm_pool(
    lan_url: str = DEFAULT_LAN_URL,
    local_url: str = DEFAULT_LOCAL_URL,
) -> AdaptiveLLMPool:
    global _GLOBAL_POOL
    with _GLOBAL_POOL_LOCK:
        if _GLOBAL_POOL is None:
            _GLOBAL_POOL = AdaptiveLLMPool(lan_url=lan_url, local_url=local_url)
        return _GLOBAL_POOL
