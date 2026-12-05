"""
D&D Book Ingestion Studio — Local FastAPI Server & Background Worker.

Launch:
    py server.py
    # Then open http://localhost:8765 in Chrome/Edge
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import pypdfium2 as pdfium
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.book_compositor import BOOK_ROLES, compose_book_package, load_book_meta, save_book_meta
from src.book_cursor import (
    BookCursor,
    DecoderConfig,
    DivideAndConquerDecoder,
    OllamaClient,
    patch_block_in_canonical_markdown,
    polish_page_markdown,
)
from src.book_summarizer import (
    build_library_catalog,
    build_summary_graph_nodes_and_edges,
    summarize_book_package,
)
from src.ifttt_rules import (
    backtest_rule,
    delete_ifttt_rule,
    load_corrections,
    load_ifttt_rules,
    mine_candidate_rules,
    record_layout_corrections,
    upsert_ifttt_rule,
)
from src.image_recreator import (
    DEFAULT_IMAGE_MODEL,
    STYLE_MOD_PRESETS,
    ImageGenError,
    extract_block_diffusion_prompt,
    generate_recreation_image,
    modify_diffusion_prompt,
)
from src.layout_engine import HybridLayoutEngine, LayoutConfig
from src.map_grid_extractor import render_map_spec_svg
from src.pdf_loader import extract_pdf_pages, parse_page_spec
from src.prereader import BookPreReader
from src.qa_agents import (
    audit_book_continuity,
    audit_page_deterministic,
    clear_infra_false_flags,
    heal_page_autonomous,
)
from src.rationalizer import apply_rationalization_fixes, rationalize_page
from src.rules_chat import PAGE_CHARS, run_rules_chat_turn
from src.llm_pool import PRIORITY_INTERACTIVE, PoolOllamaAdapter, get_global_llm_pool
from src.block_normalizer import normalize_decoded_block
from src.dot_renderer import extract_block_dot_source, modify_dot_source, render_dot_to_png_bytes
from src.semantic_index import DEFAULT_EMBED_URL, Embedder768, RulesKnowledgeBase

BOOKS_DIR = ROOT / "books"
WORKSPACE_DIR = ROOT / "workspace"
KNOWLEDGE_DIR = ROOT / "knowledge"
STUDIO_HTML = ROOT / "tools" / "studio.html"
READER_HTML = ROOT / "tools" / "reader.html"
GRAPH_2D_HTML = ROOT / "tools" / "graph_2d.html"
GRAPH_3D_HTML = ROOT / "tools" / "graph_3d.html"
CHAT_HTML = ROOT / "tools" / "chat.html"
LATEX_JS = ROOT / "tools" / "latex_renderer.js"
DOT_JS = ROOT / "tools" / "dot_renderer.js"
KB_PATH = KNOWLEDGE_DIR / "dnd_rules.db"
IFTTT_RULES_PATH = KNOWLEDGE_DIR / "ifttt_rules.json"
DEFAULT_VLM_URL = "http://192.168.0.9:11434"
DEFAULT_OLLAMA_URL = DEFAULT_VLM_URL  # Backward-compatible alias

app = FastAPI(title="D&D Book Ingestion Studio")


# ======================================================================
# Global Background Job Manager (Resumable, Thread-Safe, Clean Stop)
# ======================================================================
class JobManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.state: dict[str, Any] = {
            "running": False,
            "mode": None,
            "book_id": None,
            "current_page": None,
            "completed": 0,
            "total": 0,
            "started_at": None,
            "finished_at": None,
            "error": None,
            "logs": [],
        }

    def log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with self.lock:
            self.state["logs"].append(line)
            if len(self.state["logs"]) > 200:
                self.state["logs"] = self.state["logs"][-200:]

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.state, logs=list(self.state["logs"]))

    def request_stop(self) -> None:
        self.stop_event.set()
        self.log("Stop requested — finishing current step safely...")

    def start(self, target_fn, *, mode: str, book_id: str, total: int) -> bool:
        with self.lock:
            if self.state["running"]:
                return False
            self.stop_event.clear()
            self.state = {
                "running": True,
                "mode": mode,
                "book_id": book_id,
                "current_page": None,
                "completed": 0,
                "total": total,
                "started_at": time.time(),
                "finished_at": None,
                "error": None,
                "logs": [],
            }

        def runner():
            import contextlib

            ml = (mode or "").lower()
            if any(k in ml for k in ("decode", "ocr", "ingest")):
                pin_ctx = get_global_llm_pool().pin_batch_model("lan_9", "richardyoung/olmocr2:7b-q8")
            elif any(k in ml for k in ("qa", "package", "summar", "rationaliz")):
                pin_ctx = get_global_llm_pool().pin_batch_model("lan_9", "gemma4:latest")
            else:
                pin_ctx = contextlib.nullcontext()
            try:
                with pin_ctx:
                    target_fn()
            except Exception as e:
                self.log(f"ERROR: {e}")
                with self.lock:
                    self.state["error"] = str(e)
            finally:
                with self.lock:
                    self.state["running"] = False
                    self.state["finished_at"] = time.time()

        self.thread = threading.Thread(target=runner, daemon=True)
        self.thread.start()
        return True


JOBS = JobManager()


class AmbientLayoutWorker:
    """
    Low-priority ambient background worker that runs pure-CPU HybridLayoutEngine
    on unprocessed RAW pages whenever the Studio is idle:
      - Yields immediately when a foreground batch job (`JOBS`) is running,
        a VLM decode is in flight, or interactive user activity happened recently.
      - Prioritizes the user's currently open book (`active_book_id`).
      - Acquires non-blocking per-page locks and strictly skips existing `layout_p-*.json`
        files, so it NEVER overwrites human edits or blocks interactive clicks.
    """

    def __init__(self, idle_grace_s: float = 2.0, poll_interval_s: float = 1.0):
        self.idle_grace_s = float(idle_grace_s)
        self.poll_interval_s = float(poll_interval_s)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.enabled: bool = True
        self.active_book_id: Optional[str] = None
        self.last_activity_ts: float = 0.0
        self.state_info: dict[str, Any] = {
            "enabled": True,
            "state": "idle",  # idle | working | yielding | paused
            "book_id": None,
            "current_page": None,
            "processed_session": 0,
            "remaining_in_book": 0,
            "total_in_book": 0,
            "last_error": None,
        }

    def note_activity(self, book_id: Optional[str] = None) -> None:
        with self.lock:
            self.last_activity_ts = time.time()
            if book_id:
                self.active_book_id = book_id.lower()

    def set_enabled(self, enabled: bool) -> dict[str, Any]:
        with self.lock:
            self.enabled = bool(enabled)
            self.state_info["enabled"] = self.enabled
            if not self.enabled:
                self.state_info["state"] = "paused"
                self.state_info["current_page"] = None
            return dict(self.state_info)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.state_info)

    def is_system_busy(self) -> bool:
        if not self.enabled:
            return True
        if JOBS.state.get("running"):
            return True
        if _VLM_DECODE_LOCK.locked():
            return True
        with self.lock:
            if (time.time() - self.last_activity_ts) < self.idle_grace_s:
                return True
        return False

    def _candidate_books(self) -> list[str]:
        if not BOOKS_DIR.exists():
            return []
        found = [p.stem.lower() for p in sorted(BOOKS_DIR.glob("*.pdf"))]
        with self.lock:
            active = self.active_book_id
        if active and active in found:
            found.remove(active)
            found.insert(0, active)
        return found

    def step_once(self) -> bool:
        """
        Processes at most ONE unprocessed RAW page if the system is not busy.
        Returns True if a page was laid out, False if idle/yielding/nothing left.
        """
        if not self.enabled:
            with self.lock:
                self.state_info["state"] = "paused"
                self.state_info["current_page"] = None
            return False

        if self.is_system_busy():
            with self.lock:
                self.state_info["state"] = "yielding"
                self.state_info["current_page"] = None
            return False

        for bid in self._candidate_books():
            try:
                total = get_book_page_count(bid)
                dirs = get_book_dirs(bid)
                layouts_dir = dirs["layouts"]
            except Exception:
                continue

            missing = [p for p in range(1, total + 1) if not (layouts_dir / f"layout_p-{p}.json").exists()]
            if not missing:
                continue

            for pnum in missing:
                if self.stop_event.is_set() or self.is_system_busy():
                    with self.lock:
                        self.state_info["state"] = "yielding" if self.enabled else "paused"
                        self.state_info["current_page"] = None
                    return False

                lk = get_page_lock(bid, pnum)
                if not lk.acquire(blocking=False):
                    # User is actively interacting with this page; skip immediately
                    continue
                try:
                    lpath = layouts_dir / f"layout_p-{pnum}.json"
                    if lpath.exists():
                        continue
                    with self.lock:
                        self.state_info.update(
                            {
                                "enabled": self.enabled,
                                "state": "working",
                                "book_id": bid,
                                "current_page": pnum,
                                "remaining_in_book": len(missing),
                                "total_in_book": total,
                            }
                        )
                    ensure_page_layout(bid, pnum, force=False)
                    with self.lock:
                        self.state_info["processed_session"] += 1
                        self.state_info["remaining_in_book"] = max(0, len(missing) - 1)
                        self.state_info["last_error"] = None
                    return True
                except Exception as exc:
                    with self.lock:
                        self.state_info["last_error"] = f"{bid} p-{pnum}: {exc}"
                    return False
                finally:
                    lk.release()

        # All pages across all books are laid out!
        with self.lock:
            self.state_info["state"] = "idle"
            self.state_info["current_page"] = None
            self.state_info["remaining_in_book"] = 0
        return False

    def start(self) -> None:
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()

        def loop():
            while not self.stop_event.is_set():
                did_work = self.step_once()
                # Gentle pacing: brief 50ms yield between pages, longer poll when idle/busy
                self.stop_event.wait(0.05 if did_work else self.poll_interval_s)

        self.thread = threading.Thread(target=loop, name="ambient-layout", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()


AMBIENT = AmbientLayoutWorker()
_PDF_PAGE_COUNT_CACHE: dict[str, int] = {}
_EMBEDDER_CACHE: dict[str, Embedder768] = {}
_PAGE_LOCKS: dict[tuple[str, int], threading.Lock] = {}
_PAGE_LOCKS_GUARD = threading.Lock()
_VLM_DECODE_LOCK = threading.Lock()
_REVIEW_STATE_LOCK = threading.Lock()


def _atomic_write_json(path: Path, data: Any, *, ensure_ascii: bool = False) -> None:
    """Atomically writes JSON via a sibling temp file + os.replace so concurrent readers never see a truncated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=ensure_ascii), encoding="utf-8")
    os.replace(tmp, path)


def get_page_lock(book_id: str, pnum: int) -> threading.Lock:
    key = (book_id.lower(), int(pnum))
    with _PAGE_LOCKS_GUARD:
        lk = _PAGE_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _PAGE_LOCKS[key] = lk
        return lk


def get_cached_embedder(embed_url: str = DEFAULT_EMBED_URL) -> Embedder768:
    emb = _EMBEDDER_CACHE.get(embed_url)
    if emb is None or not emb.online:
        emb = Embedder768(embed_url=embed_url)
        _EMBEDDER_CACHE[embed_url] = emb
    return emb


# ======================================================================
# Book & Page Path Helpers
# ======================================================================
def get_book_pdf(book_id: str) -> Path:
    pdf = BOOKS_DIR / f"{book_id}.pdf"
    if not pdf.exists():
        raise HTTPException(status_code=404, detail=f"Book PDF not found: {book_id}.pdf")
    return pdf


def get_book_page_count(book_id: str) -> int:
    if book_id in _PDF_PAGE_COUNT_CACHE:
        return _PDF_PAGE_COUNT_CACHE[book_id]
    pdf = get_book_pdf(book_id)
    doc = pdfium.PdfDocument(str(pdf))
    n = len(doc)
    doc.close()
    _PDF_PAGE_COUNT_CACHE[book_id] = n
    return n


def get_book_dirs(book_id: str) -> dict[str, Path]:
    out = WORKSPACE_DIR / book_id
    d = {
        "root": out,
        "pages": out / "pages",
        "layouts": out / "layouts",
        "decoded": out / "pages_decoded",
        "assets": out / "assets",
        "recreations": out / "recreations",
        "review": out / "review_state.json",
    }
    for k in ("root", "pages", "layouts", "decoded", "assets", "recreations"):
        d[k].mkdir(parents=True, exist_ok=True)
    return d


def load_review_state(book_id: str) -> dict[str, Any]:
    rpath = get_book_dirs(book_id)["review"]
    with _REVIEW_STATE_LOCK:
        if rpath.exists():
            raw = rpath.read_text(encoding="utf-8").strip()
            if raw:
                return json.loads(raw)
        return {}


def save_review_state(book_id: str, data: dict[str, Any]) -> None:
    rpath = get_book_dirs(book_id)["review"]
    with _REVIEW_STATE_LOCK:
        _atomic_write_json(rpath, data)


def ensure_page_extracted(book_id: str, pnum: int) -> dict[str, Any]:
    pdf = get_book_pdf(book_id)
    dirs = get_book_dirs(book_id)
    legacy = ROOT / book_id if (ROOT / book_id / "p-1" / "original").exists() else None
    entries = extract_pdf_pages(pdf, dirs["pages"], dpi=300, pages=[pnum], existing_dmg_dir=legacy)
    if not entries:
        raise HTTPException(status_code=404, detail=f"Page {pnum} out of range for {book_id}")
    return entries[0]


def ensure_page_layout(
    book_id: str,
    pnum: int,
    force: bool = False,
    force_rotation_deg: Optional[int] = None,
    min_col_gutter: Optional[int] = None,
    min_row_gutter: Optional[int] = None,
) -> dict[str, Any]:
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    lpath = dirs["layouts"] / f"layout_{pid}.json"
    if lpath.exists() and not force:
        return json.loads(lpath.read_text(encoding="utf-8"))

    entry = ensure_page_extracted(book_id, pnum)
    cfg = LayoutConfig()
    if min_col_gutter is not None:
        cfg.min_col_gutter_px = int(min_col_gutter)
    if min_row_gutter is not None:
        cfg.min_row_gutter_px = int(min_row_gutter)

    engine = HybridLayoutEngine(cfg)
    layout = engine.analyze_page(
        entry["work_path"],
        page_id=pid,
        highres_path=entry["highres_path"],
        force_rotation_deg=force_rotation_deg,
    )
    _atomic_write_json(lpath, layout)
    return layout


def render_page_markdown(
    page_doc: Optional[dict[str, Any]],
    use_polished: bool = True,
    use_canonical: bool = True,
) -> str:
    if not page_doc:
        return ""
    if use_canonical and (page_doc.get("canonical_markdown") or "").strip():
        return str(page_doc["canonical_markdown"]).strip()
    if use_polished and page_doc.get("polished_markdown"):
        return str(page_doc["polished_markdown"]).strip()
    lines: list[str] = []
    hdrs = page_doc.get("running_headers") or []
    p_lbl = page_doc.get("printed_page") or page_doc.get("pdf_page")
    if hdrs:
        lines.append(f"## {hdrs[0]} *(p. {p_lbl})*\n")
    for blk in page_doc.get("blocks", []):
        role = blk.get("role", "paragraph")
        if role == "noise":
            continue
        content = (blk.get("content") or "").strip()
        if not content:
            continue
        if blk.get("stitched_from") and lines and not lines[-1].startswith(("#", "|", "![", ">")):
            prev = lines.pop().rstrip()
            lines.append((f"{prev[:-1]}{content}\n") if prev.endswith("-") else f"{prev} {content}\n")
        elif role == "header":
            lines.append(f"### {content.lstrip('#').strip()}\n")
        elif role == "caption":
            lines.append(f"*{content}*\n")
        elif role == "footnote":
            lines.append(f"> {content}\n")
        else:
            lines.append(f"{content}\n")
    return "\n".join(lines).strip()


# ======================================================================
# Request Models
# ======================================================================
class LayoutRunRequest(BaseModel):
    force_rotation_deg: Optional[int] = None
    min_col_gutter: Optional[int] = None
    min_row_gutter: Optional[int] = None


class LayoutSaveRequest(BaseModel):
    blocks: list[dict[str, Any]]
    printed_page: Optional[int] = None
    review_status: Optional[str] = None
    review_note: Optional[str] = None


class DecodeRequest(BaseModel):
    block_id: Optional[str] = None
    only_changed: bool = False
    ollama_url: str = DEFAULT_OLLAMA_URL
    force: bool = True
    canonical_action: str = "keep"  # keep | patch | reset


class ContentSaveRequest(BaseModel):
    blocks: list[dict[str, Any]]
    printed_page: Optional[int] = None
    running_headers: Optional[list[str]] = None
    canonical_markdown: Optional[str] = None
    canonical_action: Optional[str] = None  # keep | patch | reset
    polished_markdown: Optional[str] = None
    review_status: Optional[str] = None
    review_note: Optional[str] = None


class MergeTableBlocksRequest(BaseModel):
    block_ids: list[str]


class ClearReocrRequest(BaseModel):
    block_ids: Optional[list[str]] = None  # None/empty = dismiss all pending re-OCR blocks on page


class JobStartRequest(BaseModel):
    book_id: str
    mode: str = "decode_range"  # layout_only | refresh_unedited_layouts | visual_audit | decode_range | autorun
    pages: Optional[str] = None
    chapter: Optional[str] = None
    start_page: int = 1
    end_page: Optional[int] = None
    force: bool = False
    auto_polish: bool = False
    pre_ocr_visual_diff: bool = False
    ollama_url: str = DEFAULT_VLM_URL
    embed_url: str = DEFAULT_EMBED_URL


class PolishRequest(BaseModel):
    ollama_url: str = DEFAULT_VLM_URL
    model: str = "gemma4:latest"


class RationalizeRequest(BaseModel):
    ollama_url: str = DEFAULT_VLM_URL
    model: str = "gemma4:latest"
    auto_flag: bool = True


class RationalizeApplyRequest(BaseModel):
    fix_indices: Optional[list[int]] = None  # None = apply all proposed fixes
    fixes: Optional[list[dict[str, Any]]] = None  # Optional direct fix override list


class PreReadRequest(BaseModel):
    toc: Optional[str] = None
    glossary: Optional[str] = None
    index: Optional[str] = None
    force: bool = False
    vlm_url: str = DEFAULT_VLM_URL


class ReviewStatusRequest(BaseModel):
    status: str = "unreviewed"  # unreviewed | verified | flagged
    note: Optional[str] = None


class CorpusRefsRequest(BaseModel):
    reference_books: list[str] = []
    configured: bool = True


class PromptModRequest(BaseModel):
    block_id: Optional[str] = None
    base_prompt: Optional[str] = None
    modification: str = ""
    ollama_url: str = DEFAULT_VLM_URL
    model: str = "gemma4:latest"


class RecreateImageRequest(BaseModel):
    block_id: Optional[str] = None
    prompt: Optional[str] = None
    mode: str = "verbatim"  # verbatim | modified
    modification: str = ""
    backend: str = "ollama"  # ollama | openai | a1111 | comfyui
    image_url: str = DEFAULT_VLM_URL
    image_model: str = DEFAULT_IMAGE_MODEL
    width: int = 768
    height: int = 768
    steps: Optional[int] = None
    seed: Optional[int] = None
    negative_prompt: str = ""
    api_key: str = ""
    ollama_url: str = DEFAULT_VLM_URL
    llm_model: str = "gemma4:latest"


class AmbientToggleRequest(BaseModel):
    enabled: bool = True


class ApproveAssetVariantRequest(BaseModel):
    block_id: str
    recreation_filename: str
    label: str = "Alternate"
    set_active: bool = True


class SelectAssetVariantRequest(BaseModel):
    block_id: str
    variant_id: str


class DeleteAssetVariantRequest(BaseModel):
    block_id: str
    variant_id: str


# ======================================================================
# Routes: UI & Health
# ======================================================================
@app.get("/", response_class=HTMLResponse)
def serve_studio():
    if not STUDIO_HTML.exists():
        return HTMLResponse("<h1>tools/studio.html missing</h1>", status_code=404)
    return HTMLResponse(STUDIO_HTML.read_text(encoding="utf-8"))


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/api/status")
def api_status(ollama_url: str = DEFAULT_VLM_URL, embed_url: str = DEFAULT_EMBED_URL):
    cli = OllamaClient(ollama_url, timeout_s=4)
    lan_ok = cli.is_reachable()
    lan_models = sorted(cli._available_models or [])

    emb = get_cached_embedder(embed_url)
    return {
        "vlm_url": ollama_url,
        "ollama_url": ollama_url,
        "ollama_online": lan_ok,
        "ollama_models": lan_models,
        "think_enabled": False,
        "embedder_online": emb.online,
        "embedder_url": emb.embed_url,
        "kb_exists": KB_PATH.exists(),
        "job": JOBS.snapshot(),
        "ambient": AMBIENT.snapshot(),
    }


@app.post("/api/ambient/toggle")
def api_toggle_ambient(req: AmbientToggleRequest):
    info = AMBIENT.set_enabled(req.enabled)
    return {"ok": True, "ambient": info}


# ======================================================================
# Routes: Books & Page Grid
# ======================================================================
@app.get("/api/books")
def api_books():
    BOOKS_DIR.mkdir(parents=True, exist_ok=True)
    books = []
    for pdf in sorted(BOOKS_DIR.glob("*.pdf")):
        bid = pdf.stem.lower()
        total = get_book_page_count(bid)
        dirs = get_book_dirs(bid)
        laid_out = len(list(dirs["layouts"].glob("layout_p-*.json")))
        decoded_files = list(dirs["decoded"].glob("decoded_p-*.json"))
        review = load_review_state(bid)
        verified = sum(1 for v in review.values() if v.get("status") == "verified")
        flagged = sum(1 for v in review.values() if v.get("status") == "flagged")
        books.append(
            {
                "book_id": bid,
                "filename": pdf.name,
                "total_pages": total,
                "laid_out": laid_out,
                "decoded": len(decoded_files),
                "verified": verified,
                "flagged": flagged,
                "has_book_md": (dirs["root"] / "book.md").exists(),
            }
        )
    return {"books": books}


@app.get("/api/books/{book_id}/pages")
def api_book_pages(book_id: str):
    total = get_book_page_count(book_id)
    dirs = get_book_dirs(book_id)
    review = load_review_state(book_id)

    pages = []
    for p in range(1, total + 1):
        pid = f"p-{p}"
        lpath = dirs["layouts"] / f"layout_{pid}.json"
        dpath = dirs["decoded"] / f"decoded_{pid}.json"
        rinfo = review.get(pid, {})

        status = "raw"
        page_type = None
        rot_deg = 0
        block_count = 0
        printed_page = None
        has_tables = False
        has_art = False

        if lpath.exists():
            status = "laid_out"
            try:
                lmeta = json.loads(lpath.read_text(encoding="utf-8"))
                pm = lmeta.get("page_metadata", {})
                page_type = pm.get("page_type")
                rot_deg = pm.get("body_rotation_deg", 0)
                block_count = pm.get("total_reading_blocks", 0)
                has_art = pm.get("total_illustrations", 0) > 0
                has_tables = any(b.get("role") == "table" for b in lmeta.get("blocks", []))
            except Exception:
                pass
        if dpath.exists():
            status = "decoded"
            try:
                ddoc = json.loads(dpath.read_text(encoding="utf-8"))
                printed_page = ddoc.get("printed_page")
            except Exception:
                pass

        pages.append(
            {
                "pdf_page": p,
                "page_id": pid,
                "printed_page": printed_page,
                "status": status,
                "review_status": rinfo.get("status", "unreviewed"),
                "review_note": rinfo.get("note", ""),
                "page_type": page_type,
                "rot_deg": rot_deg,
                "block_count": block_count,
                "has_tables": has_tables,
                "has_art": has_art,
            }
        )
    return {"book_id": book_id, "total_pages": total, "pages": pages}


# ======================================================================
# Routes: Single Page Inspection, Editing, & Targeted Re-Decode
# ======================================================================
@app.get("/api/books/{book_id}/page/{pnum}")
def api_get_page(book_id: str, pnum: int):
    AMBIENT.note_activity(book_id)
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    with get_page_lock(book_id, pnum):
        layout = ensure_page_layout(book_id, pnum, force=False)
    dpath = dirs["decoded"] / f"decoded_{pid}.json"
    decoded = json.loads(dpath.read_text(encoding="utf-8")) if dpath.exists() else None
    review = load_review_state(book_id).get(pid, {"status": "unreviewed", "note": ""})

    return {
        "book_id": book_id,
        "pdf_page": pnum,
        "page_id": pid,
        "layout": layout,
        "decoded": decoded,
        "markdown": render_page_markdown(decoded),
        "review": review,
    }


@app.get("/api/books/{book_id}/page/{pnum}/image")
def api_get_page_image(book_id: str, pnum: int, rotated: bool = False):
    entry = ensure_page_extracted(book_id, pnum)
    img_path = Path(entry["work_path"])
    # Resize large 300-DPI PNGs to ~1000px wide for instant crisp browser display
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        if rotated:
            im = im.rotate(-90, expand=True)
        if im.width > 1100:
            sc = 1100 / float(im.width)
            im = im.resize((1100, int(im.height * sc)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        return Response(content=buf.getvalue(), media_type="image/jpeg")


@app.get("/api/books/{book_id}/assets/{filename}")
def api_get_asset(book_id: str, filename: str):
    fpath = (get_book_dirs(book_id)["assets"] / Path(filename).name).resolve()
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(str(fpath))


@app.get("/api/books/{book_id}/recreations/{filename}")
def api_get_recreation(book_id: str, filename: str):
    fpath = (get_book_dirs(book_id)["recreations"] / Path(filename).name).resolve()
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="Recreation image not found")
    return FileResponse(str(fpath))


@app.get("/api/recreate/presets")
def api_recreate_presets():
    return {"presets": STYLE_MOD_PRESETS, "default_model": DEFAULT_IMAGE_MODEL, "default_url": DEFAULT_VLM_URL}


def _find_decoded_block(book_id: str, pnum: int, block_id: Optional[str]) -> Optional[dict[str, Any]]:
    if not block_id:
        return None
    dirs = get_book_dirs(book_id)
    dpath = dirs["decoded"] / f"decoded_p-{pnum}.json"
    if not dpath.exists():
        return None
    page_doc = json.loads(dpath.read_text(encoding="utf-8"))
    short_id = block_id.split(":")[-1]
    for b in page_doc.get("blocks", []):
        if b.get("id") == block_id or str(b.get("id", "")).endswith(f":{short_id}"):
            return b
    return None


@app.post("/api/books/{book_id}/page/{pnum}/recreate/modify-prompt")
def api_modify_recreate_prompt(book_id: str, pnum: int, req: PromptModRequest):
    blk = _find_decoded_block(book_id, pnum, req.block_id)
    base_prompt = (req.base_prompt or "").strip() or (extract_block_diffusion_prompt(blk) if blk else "")
    if not base_prompt:
        raise HTTPException(status_code=400, detail="No base diffusion prompt found for this block.")
    mod = (req.modification or "").strip()
    if not mod:
        return {"ok": True, "base_prompt": base_prompt, "modified_prompt": base_prompt, "modification": "", "elapsed_s": 0.0}

    cli = OllamaClient(req.ollama_url, timeout_s=120)
    if not cli.is_reachable():
        raise HTTPException(status_code=503, detail=f"Ollama LLM not reachable at {req.ollama_url}")
    t0 = time.time()
    is_dot_src = bool(re.search(r"\b(?:strict\s+)?(?:di)?graph\b[^{]*\{", base_prompt, re.I))
    with _VLM_DECODE_LOCK:
        if is_dot_src:
            rewritten = modify_dot_source(base_prompt, mod, cli, model=req.model)
        else:
            rewritten = modify_diffusion_prompt(base_prompt, mod, cli, model=req.model)
    elapsed = round(time.time() - t0, 2)
    JOBS.log(f"Modified diffusion prompt for p-{pnum}:{req.block_id or 'custom'} ({elapsed}s).")
    return {
        "ok": True,
        "base_prompt": base_prompt,
        "modified_prompt": rewritten,
        "modification": mod,
        "elapsed_s": elapsed,
    }


@app.post("/api/books/{book_id}/page/{pnum}/recreate")
def api_recreate_image(book_id: str, pnum: int, req: RecreateImageRequest):
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    blk = _find_decoded_block(book_id, pnum, req.block_id)
    orig_asset_url = None
    if blk and blk.get("asset_path"):
        orig_asset_url = f"/api/books/{book_id}/assets/{Path(blk['asset_path']).name}"

    # DOT / Graphviz Renderer Path: renders exact crisp diagram PNGs instead of diffusion hallucinations!
    block_dot = extract_block_dot_source(blk) if blk else ""
    req_backend = (req.backend or "").strip().lower()
    use_dot = req_backend in ("dot", "graphviz")
    if use_dot:
        dot_src = (req.prompt or "").strip() or block_dot
        if not dot_src:
            raise HTTPException(status_code=400, detail="No DOT diagram source found for this block.")
        if req.mode == "modified" and req.modification.strip() and dot_src == block_dot:
            cli = OllamaClient(req.ollama_url, timeout_s=120)
            if not cli.is_reachable():
                raise HTTPException(status_code=503, detail=f"Ollama LLM not reachable at {req.ollama_url}")
            with _VLM_DECODE_LOCK:
                dot_src = modify_dot_source(dot_src, req.modification, cli, model=req.llm_model)
        title_m = re.search(r"!\[([^\]]+)\]", str((blk or {}).get("content") or ""))
        title = title_m.group(1).strip() if title_m else ""
        t0 = time.time()
        try:
            png_bytes, meta = render_dot_to_png_bytes(
                dot_src,
                width=int(req.width or 768),
                height=int(req.height or 540),
                theme=(req.image_model or "parchment").strip() or "parchment",
                title=title,
            )
        except Exception as e:
            JOBS.log(f"DOT render failed ({pid}:{req.block_id}): {e}")
            return {
                "ok": False,
                "error": str(e),
                "hint": "Check the DOT syntax in the editor box above.",
                "base_prompt": block_dot,
                "prompt_used": dot_src,
                "original_asset_url": orig_asset_url,
            }
        elapsed = round(time.time() - t0, 2)
        short_id = (req.block_id or "custom").split(":")[-1]
        ts = int(time.time())
        fname = f"{pid}_{short_id}_{ts}.png"
        out_path = dirs["recreations"] / fname
        out_path.write_bytes(png_bytes)
        (dirs["recreations"] / f"{pid}_{short_id}_{ts}.json").write_text(
            json.dumps(
                {
                    "book_id": book_id,
                    "page_id": pid,
                    "block_id": req.block_id,
                    "mode": req.mode,
                    "modification": req.modification,
                    "base_prompt": block_dot,
                    "prompt_used": dot_src,
                    "meta": meta,
                    "elapsed_s": elapsed,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        JOBS.log(f"Rendered DOT diagram {pid}:{short_id} via {meta.get('engine')} ({meta.get('theme')}) in {elapsed}s -> {fname}")
        return {
            "ok": True,
            "image_url": f"/api/books/{book_id}/recreations/{fname}",
            "filename": fname,
            "original_asset_url": orig_asset_url,
            "base_prompt": block_dot,
            "prompt_used": dot_src,
            "meta": meta,
            "elapsed_s": elapsed,
        }

    base_prompt = extract_block_diffusion_prompt(blk) if blk else ""
    final_prompt = (req.prompt or "").strip() or base_prompt
    if not final_prompt:
        raise HTTPException(status_code=400, detail="No diffusion prompt available. Re-decode the artwork block first.")

    # Auto-apply prompt mod if user chose `modified` mode and passed a modification without pre-rewriting
    if req.mode == "modified" and req.modification.strip() and final_prompt == base_prompt:
        cli = OllamaClient(req.ollama_url, timeout_s=120)
        if not cli.is_reachable():
            raise HTTPException(status_code=503, detail=f"Ollama LLM not reachable at {req.ollama_url}")
        with _VLM_DECODE_LOCK:
            final_prompt = modify_diffusion_prompt(base_prompt, req.modification, cli, model=req.llm_model)

    t0 = time.time()
    try:
        png_bytes, meta = generate_recreation_image(
            final_prompt,
            backend=req.backend,
            base_url=req.image_url,
            model=req.image_model,
            width=req.width,
            height=req.height,
            steps=req.steps,
            seed=req.seed,
            negative_prompt=req.negative_prompt,
            api_key=req.api_key,
        )
    except ImageGenError as e:
        JOBS.log(f"Recreate failed ({req.backend}): {e}")
        return {
            "ok": False,
            "error": str(e),
            "hint": e.hint,
            "status_code": e.status_code,
            "base_prompt": base_prompt,
            "prompt_used": final_prompt,
            "original_asset_url": orig_asset_url,
        }

    elapsed = round(time.time() - t0, 2)
    short_id = (req.block_id or "custom").split(":")[-1]
    ts = int(time.time())
    fname = f"{pid}_{short_id}_{ts}.png"
    out_path = dirs["recreations"] / fname
    out_path.write_bytes(png_bytes)
    (dirs["recreations"] / f"{pid}_{short_id}_{ts}.json").write_text(
        json.dumps(
            {
                "book_id": book_id,
                "page_id": pid,
                "block_id": req.block_id,
                "mode": req.mode,
                "modification": req.modification,
                "base_prompt": base_prompt,
                "prompt_used": final_prompt,
                "meta": meta,
                "elapsed_s": elapsed,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    JOBS.log(f"Recreated {pid}:{short_id} via {req.backend}/{meta.get('model')} in {elapsed}s -> {fname}")
    return {
        "ok": True,
        "image_url": f"/api/books/{book_id}/recreations/{fname}",
        "filename": fname,
        "original_asset_url": orig_asset_url,
        "base_prompt": base_prompt,
        "prompt_used": final_prompt,
        "meta": meta,
        "elapsed_s": elapsed,
    }


def _ensure_block_asset_variants(blk: dict[str, Any]) -> list[dict[str, Any]]:
    """Initializes `original_asset_path`, `asset_variants`, and `active_asset_id` on a visual block if absent."""
    orig_path = blk.get("original_asset_path") or blk.get("asset_path")
    if orig_path and not blk.get("original_asset_path"):
        blk["original_asset_path"] = orig_path
    variants = list(blk.get("asset_variants") or [])
    if orig_path and not any(v.get("id") == "original" for v in variants):
        variants.insert(
            0,
            {
                "id": "original",
                "label": "Original Scan",
                "path": orig_path,
                "kind": "original",
                "model": None,
                "style_mod": None,
                "seed": None,
                "prompt": None,
            },
        )
    blk["asset_variants"] = variants
    if not blk.get("active_asset_id"):
        blk["active_asset_id"] = "original"
    return variants


def _apply_active_asset_path(page_doc: dict[str, Any], blk: dict[str, Any], new_rel_path: str) -> None:
    """Swaps the active image asset path inside the block's metadata, content Markdown, and polished_markdown."""
    old_path = blk.get("asset_path")
    blk["asset_path"] = new_rel_path
    if isinstance(blk.get("structured_visual"), dict):
        blk["structured_visual"]["asset_path"] = new_rel_path

    content = str(blk.get("content") or "")
    if old_path and old_path in content:
        blk["content"] = content.replace(old_path, new_rel_path)
    elif re.search(r"!\[(.*?)\]\(assets/[^)]+\)", content):
        blk["content"] = re.sub(r"(!\[.*?\]\()assets/[^)]+(\))", rf"\g<1>{new_rel_path}\g<2>", content, count=1)

    if old_path and page_doc.get("polished_markdown") and old_path in page_doc["polished_markdown"]:
        page_doc["polished_markdown"] = page_doc["polished_markdown"].replace(old_path, new_rel_path)


@app.post("/api/books/{book_id}/page/{pnum}/assets/approve")
def api_approve_asset_variant(book_id: str, pnum: int, req: ApproveAssetVariantRequest):
    AMBIENT.note_activity(book_id)
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    dpath = dirs["decoded"] / f"decoded_{pid}.json"
    if not dpath.exists():
        raise HTTPException(status_code=404, detail=f"Page {pid} is not decoded yet.")

    rec_name = Path(req.recreation_filename).name
    rec_path = dirs["recreations"] / rec_name
    if not rec_path.exists():
        raise HTTPException(status_code=404, detail=f"Recreation image not found: {rec_name}")

    # Load recreation sidecar metadata if available
    rec_meta: dict[str, Any] = {}
    meta_path = rec_path.with_suffix(".json")
    if meta_path.exists():
        try:
            rec_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    short_id = req.block_id.split(":")[-1]
    ts = int(time.time())
    alt_fname = f"{pid}_{short_id}_alt_{ts}.webp"
    alt_path = dirs["assets"] / alt_fname
    with Image.open(rec_path) as im:
        im.convert("RGB").save(alt_path, format="WEBP", quality=88, method=4)
    rel_alt = f"assets/{alt_fname}"

    new_var = {
        "id": f"alt_{ts}",
        "label": (req.label or "Alternate").strip()[:60],
        "path": rel_alt,
        "kind": "recreation",
        "model": (rec_meta.get("meta") or {}).get("model"),
        "backend": (rec_meta.get("meta") or {}).get("backend"),
        "seed": (rec_meta.get("meta") or {}).get("seed"),
        "style_mod": rec_meta.get("modification") or None,
        "prompt": rec_meta.get("prompt_used") or None,
        "created_at": ts,
    }

    with get_page_lock(book_id, pnum):
        page_doc = json.loads(dpath.read_text(encoding="utf-8"))
        target_blk = next(
            (b for b in page_doc.get("blocks", []) if b.get("id") == req.block_id or str(b.get("id", "")).endswith(f":{short_id}")),
            None,
        )
        if not target_blk:
            raise HTTPException(status_code=404, detail=f"Block {req.block_id} not found on {pid}")

        variants = _ensure_block_asset_variants(target_blk)
        variants.append(new_var)
        target_blk["asset_variants"] = variants
        if req.set_active:
            target_blk["active_asset_id"] = new_var["id"]
            _apply_active_asset_path(page_doc, target_blk, rel_alt)

        _atomic_write_json(dpath, page_doc)

    JOBS.log(f"Approved alternate '{new_var['label']}' for {pid}:{short_id} -> {rel_alt} (active={req.set_active})")
    return {
        "ok": True,
        "variant": new_var,
        "decoded": page_doc,
        "markdown": render_page_markdown(page_doc),
    }


@app.put("/api/books/{book_id}/page/{pnum}/assets/select")
def api_select_asset_variant(book_id: str, pnum: int, req: SelectAssetVariantRequest):
    AMBIENT.note_activity(book_id)
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    dpath = dirs["decoded"] / f"decoded_{pid}.json"
    if not dpath.exists():
        raise HTTPException(status_code=404, detail=f"Page {pid} is not decoded yet.")

    short_id = req.block_id.split(":")[-1]
    with get_page_lock(book_id, pnum):
        page_doc = json.loads(dpath.read_text(encoding="utf-8"))
        target_blk = next(
            (b for b in page_doc.get("blocks", []) if b.get("id") == req.block_id or str(b.get("id", "")).endswith(f":{short_id}")),
            None,
        )
        if not target_blk:
            raise HTTPException(status_code=404, detail=f"Block {req.block_id} not found on {pid}")

        variants = _ensure_block_asset_variants(target_blk)
        chosen = next((v for v in variants if v.get("id") == req.variant_id), None)
        if not chosen:
            raise HTTPException(status_code=404, detail=f"Asset variant '{req.variant_id}' not found")

        target_blk["active_asset_id"] = chosen["id"]
        _apply_active_asset_path(page_doc, target_blk, chosen["path"])
        _atomic_write_json(dpath, page_doc)

    return {
        "ok": True,
        "active_variant": chosen,
        "decoded": page_doc,
        "markdown": render_page_markdown(page_doc),
    }


@app.delete("/api/books/{book_id}/page/{pnum}/assets/variant")
def api_delete_asset_variant(book_id: str, pnum: int, req: DeleteAssetVariantRequest):
    AMBIENT.note_activity(book_id)
    if req.variant_id == "original":
        raise HTTPException(status_code=400, detail="Cannot delete the original scanned asset.")
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    dpath = dirs["decoded"] / f"decoded_{pid}.json"
    if not dpath.exists():
        raise HTTPException(status_code=404, detail=f"Page {pid} is not decoded yet.")

    short_id = req.block_id.split(":")[-1]
    with get_page_lock(book_id, pnum):
        page_doc = json.loads(dpath.read_text(encoding="utf-8"))
        target_blk = next(
            (b for b in page_doc.get("blocks", []) if b.get("id") == req.block_id or str(b.get("id", "")).endswith(f":{short_id}")),
            None,
        )
        if not target_blk:
            raise HTTPException(status_code=404, detail=f"Block {req.block_id} not found on {pid}")

        variants = _ensure_block_asset_variants(target_blk)
        target_blk["asset_variants"] = [v for v in variants if v.get("id") != req.variant_id]
        if target_blk.get("active_asset_id") == req.variant_id:
            orig = next((v for v in target_blk["asset_variants"] if v.get("id") == "original"), None)
            if orig:
                target_blk["active_asset_id"] = "original"
                _apply_active_asset_path(page_doc, target_blk, orig["path"])
        _atomic_write_json(dpath, page_doc)

    return {"ok": True, "decoded": page_doc, "markdown": render_page_markdown(page_doc)}


@app.get("/api/books/{book_id}/page/{pnum}/map-redraw")
def api_map_test_redraw(book_id: str, pnum: int, block_id: str, show_fsm: bool = True):
    """
    Pure-Spec Map Redraw: renders an SVG solely from the saved JSON `structured_visual`
    map spec (without reading the scanned image) for side-by-side comparison in Studio.
    """
    blk = _find_decoded_block(book_id, pnum, block_id)
    if not blk:
        raise HTTPException(status_code=404, detail=f"Decoded block {block_id} not found on p-{pnum}")
    sv = blk.get("structured_visual") or {}
    svg = render_map_spec_svg(sv, show_fsm=show_fsm)
    orig_path = blk.get("original_asset_path") or blk.get("asset_path")
    orig_url = f"/api/books/{book_id}/assets/{Path(orig_path).name}" if orig_path else None
    g = sv.get("grid") or {}
    return {
        "ok": True,
        "svg": svg,
        "original_asset_url": orig_url,
        "map_spec": sv,
        "stats": {
            "map_encoding": sv.get("map_encoding"),
            "grid_detected": bool(sv.get("grid_detected")),
            "cols": g.get("cols", 0),
            "rows": g.get("rows", 0),
            "cell_size_ft": g.get("cell_size_ft"),
            "open_cells": g.get("open_cells", 0),
            "floor_rects": len(sv.get("floor_rects") or []),
            "rooms": len(sv.get("states") or []),
            "transitions": len(sv.get("transitions") or []),
            "portals": len(sv.get("portals") or []),
        },
    }


@app.post("/api/books/{book_id}/page/{pnum}/layout")
def api_rerun_layout(book_id: str, pnum: int, req: LayoutRunRequest):
    AMBIENT.note_activity(book_id)
    with get_page_lock(book_id, pnum):
        layout = ensure_page_layout(
            book_id,
            pnum,
            force=True,
            force_rotation_deg=req.force_rotation_deg,
            min_col_gutter=req.min_col_gutter,
            min_row_gutter=req.min_row_gutter,
        )
    return {"ok": True, "layout": layout}


@app.put("/api/books/{book_id}/page/{pnum}/layout")
def api_save_layout(book_id: str, pnum: int, req: LayoutSaveRequest):
    AMBIENT.note_activity(book_id)
    with get_page_lock(book_id, pnum):
        return _save_layout_locked(book_id, pnum, req)


def _block_role_content_mismatch(role: str, prev: Optional[dict[str, Any]]) -> bool:
    """Detects stale content whose format contradicts the block's current role (e.g. illustration holding old prose)."""
    if not prev:
        return True
    content = (prev.get("content") or "").strip()
    if not content:
        return True
    if role in ("illustration", "diagram", "map"):
        return (not prev.get("asset_path")) or ("assets/" not in content)
    if role in ("paragraph", "list", "header", "caption", "footnote", "note_or_legend"):
        return content.startswith("![") and "assets/" in content
    if role == "table":
        # Normalized Name-Value `property_list` blocks (`structured_kv`) or explicitly dismissed blocks are intentionally non-pipe!
        if prev.get("structured_kv") or prev.get("role") == "property_list" or prev.get("reocr_suppressed"):
            return False
        return "|" not in content
    return False


def _highres_bbox_changed(prev_hi: Any, new_hi: Any, tol_px: int = 4) -> bool:
    """Returns True only when a highres bbox shifted beyond sub-pixel scale rounding tolerance."""
    if not isinstance(prev_hi, list) or not isinstance(new_hi, list) or len(prev_hi) != 4 or len(new_hi) != 4:
        return prev_hi != new_hi
    return any(abs(int(a) - int(b)) > tol_px for a, b in zip(prev_hi, new_hi))


def _save_layout_locked(book_id: str, pnum: int, req: LayoutSaveRequest, record_telemetry: bool = True):
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    lpath = dirs["layouts"] / f"layout_{pid}.json"
    layout = ensure_page_layout(book_id, pnum, force=False)
    old_layout_snap = json.loads(json.dumps(layout))
    old_layout_by_id = {b["id"]: b for b in old_layout_snap.get("blocks", []) if b.get("id")}

    meta = layout["page_metadata"]
    sx_hi = meta["highres_width"] / float(max(1, meta["source_width"]))
    sy_hi = meta["highres_height"] / float(max(1, meta["source_height"]))
    sx_wk = meta["work_width"] / float(max(1, meta["source_width"]))
    sy_wk = meta["work_height"] / float(max(1, meta["source_height"]))

    cleaned_blocks = []
    for idx, b in enumerate(req.blocks):
        bid = b.get("id") or f"block_custom_{idx + 1}"
        bbox = [int(round(v)) for v in b["bbox"]]
        role = b.get("role", "paragraph")
        old_lb = old_layout_by_id.get(bid)
        # Preserve exact existing highres_bbox & work_bbox when the block's bbox did NOT move/resize
        # (prevents 1-3px integer-scaling drift from falsely flagging untouched blocks as `needs_reocr`!)
        if old_lb and old_lb.get("bbox") == bbox and (old_lb.get("meta") or {}).get("highres_bbox"):
            hi_bbox = list(old_lb["meta"]["highres_bbox"])
            wk_bbox = list(old_lb.get("work_bbox") or [
                int(round(bbox[0] * sx_wk)),
                int(round(bbox[1] * sy_wk)),
                int(round(bbox[2] * sx_wk)),
                int(round(bbox[3] * sy_wk)),
            ])
        else:
            hi_bbox = [
                int(round(bbox[0] * sx_hi)),
                int(round(bbox[1] * sy_hi)),
                int(round(bbox[2] * sx_hi)),
                int(round(bbox[3] * sy_hi)),
            ]
            wk_bbox = [
                int(round(bbox[0] * sx_wk)),
                int(round(bbox[1] * sy_wk)),
                int(round(bbox[2] * sx_wk)),
                int(round(bbox[3] * sy_wk)),
            ]
        bmeta = dict(b.get("meta") or {})
        bmeta["highres_bbox"] = hi_bbox
        cleaned_blocks.append(
            {
                "id": bid,
                "role": role,
                "bbox": bbox,
                "work_bbox": wk_bbox,
                "density_pct": b.get("density_pct", 0.0),
                "reading_order": None if role in ("running_header", "page_number", "noise") else b.get("reading_order"),
                "parent_group_id": b.get("parent_group_id"),
                "relates_to": b.get("relates_to"),
                "orientation_deg": b.get("orientation_deg", meta.get("body_rotation_deg", 0)),
                "meta": bmeta,
            }
        )

    # Re-normalize sequential 1..K reading order for active body blocks AND store layout["blocks"]
    # in canonical order (running headers -> body blocks in reading_order -> footers/noise) so
    # array order and reading_order can NEVER drift out of sync!
    meta_top = [b for b in cleaned_blocks if b["role"] == "running_header"]
    meta_bot = [b for b in cleaned_blocks if b["role"] in ("page_number", "noise")]
    body_blks = [b for b in cleaned_blocks if b["role"] not in ("running_header", "page_number", "noise")]
    body_blks.sort(key=lambda b: (b["reading_order"] if b["reading_order"] is not None else 9999))
    for i, b in enumerate(body_blks, start=1):
        b["reading_order"] = i

    layout["blocks"] = meta_top + body_blks + meta_bot
    layout["page_metadata"]["total_blocks"] = len(layout["blocks"])
    layout["page_metadata"]["total_reading_blocks"] = len(body_blks)
    layout["page_metadata"]["human_edited_layout"] = True
    _atomic_write_json(lpath, layout)

    # Keep decoded JSON roles/order/printed_page synchronized & mark ONLY new/modified blocks as `needs_reocr`
    dpath = dirs["decoded"] / f"decoded_{pid}.json"
    decoded = None
    decoded_pre_snap = None
    if dpath.exists():
        decoded = json.loads(dpath.read_text(encoding="utf-8"))
        decoded_pre_snap = decoded
    if record_telemetry and old_layout_snap is not None:
        try:
            record_layout_corrections(dirs["root"], book_id, pnum, old_layout_snap, layout, decoded=decoded_pre_snap)
        except Exception:
            pass
    if decoded is not None:
        if req.printed_page is not None:
            decoded["printed_page"] = req.printed_page
        old_by_id = {b["id"].split(":")[-1]: b for b in decoded.get("blocks", [])}
        old_order = [b["id"].split(":")[-1] for b in decoded.get("blocks", [])]
        new_dec_blocks = []
        any_needs_reocr = False
        for lb in body_blks:
            prev = old_by_id.get(lb["id"])
            is_new_or_empty = not prev or not (prev.get("content") or "").strip()
            bbox_changed = bool(prev) and (
                prev.get("bbox") != lb["bbox"]
                or _highres_bbox_changed(prev.get("highres_bbox"), lb["meta"]["highres_bbox"])
            )
            role_changed = bool(prev) and (prev.get("role") != lb["role"]) and not (
                lb["role"] == "illustration" and prev.get("role") in ("diagram", "map")
            )
            orient_changed = bool(prev) and ((prev.get("orientation_deg") or 0) != (lb.get("orientation_deg") or 0))
            real_edit = is_new_or_empty or bbox_changed or role_changed or orient_changed
            suppressed = False if real_edit else bool((prev or {}).get("reocr_suppressed"))
            content_mismatch = False if suppressed else _block_role_content_mismatch(lb["role"], prev)
            needs_reocr = bool((prev or {}).get("needs_reocr")) or real_edit or content_mismatch
            if needs_reocr:
                any_needs_reocr = True
            new_dec_blocks.append(
                {
                    **(prev or {}),
                    "id": f"{pid}:{lb['id']}",
                    "role": lb["role"],
                    "reading_order": lb["reading_order"],
                    "bbox": lb["bbox"],
                    "highres_bbox": lb["meta"]["highres_bbox"],
                    "orientation_deg": lb["orientation_deg"],
                    "content": (prev or {}).get("content", ""),
                    "needs_reocr": needs_reocr,
                    "reocr_suppressed": suppressed,
                }
            )
        new_order = [lb["id"] for lb in body_blks]
        if any_needs_reocr or new_order != old_order:
            decoded.pop("polished_markdown", None)
            decoded.pop("polish_stats", None)
        decoded["blocks"] = new_dec_blocks
        decoded["layout_dirty"] = any_needs_reocr
        _atomic_write_json(dpath, decoded)

    if req.review_status is not None or req.review_note is not None:
        rstate = load_review_state(book_id)
        cur = rstate.get(pid, {})
        if req.review_status is not None:
            cur["status"] = req.review_status
        if req.review_note is not None:
            cur["note"] = req.review_note
        rstate[pid] = cur
        save_review_state(book_id, rstate)

    return {"ok": True, "layout": layout, "decoded": decoded, "markdown": render_page_markdown(decoded)}


def _sync_layout_after_coalesced_decode(book_id: str, pnum: int, layout: dict[str, Any], page_doc: dict[str, Any]) -> None:
    """
    When P2 `coalesce_prose_blocks_for_ocr()` merges sibling boxes (e.g. [block_14, block_15])
    during full-page decode, sync `layout_p-*.json` atomically so absorbed siblings NEVER reappear
    as empty 0-char ghost blocks when the user later edits that page in Studio!
    """
    merged_groups = [b for b in (page_doc.get("blocks") or []) if len(b.get("merged_block_ids") or []) > 1]
    if not merged_groups:
        return
    dirs = get_book_dirs(book_id)
    lpath = dirs["layouts"] / f"layout_p-{pnum}.json"
    drop_ids: set[str] = set()
    update_by_id: dict[str, dict[str, Any]] = {}
    for db in merged_groups:
        mids = list(db["merged_block_ids"])
        keep_id = mids[0]
        drop_ids.update(mids[1:])
        update_by_id[keep_id] = db

    # Preserve existing reading_order (NEVER re-number by raw array order, which shoves user-drawn
    # `block_user_*` boxes appended at the end of `layout["blocks"]` to the bottom of the page!).
    meta_top: list[dict[str, Any]] = []
    meta_bot: list[dict[str, Any]] = []
    body_keep: list[dict[str, Any]] = []
    for lb in layout.get("blocks") or []:
        if lb["id"] in drop_ids:
            continue
        if lb["id"] in update_by_id:
            db = update_by_id[lb["id"]]
            lb = {
                **lb,
                "role": db.get("role", lb["role"]),
                "bbox": list(db["bbox"]),
                "meta": {**(lb.get("meta") or {}), "highres_bbox": list(db["highres_bbox"])},
            }
        role = lb.get("role")
        if role == "running_header":
            meta_top.append(lb)
        elif role in ("page_number", "noise"):
            meta_bot.append(lb)
        else:
            body_keep.append(lb)

    body_keep.sort(key=lambda b: (b.get("reading_order") if b.get("reading_order") is not None else 9999))
    for ord_idx, lb in enumerate(body_keep, start=1):
        lb["reading_order"] = ord_idx

    layout["blocks"] = meta_top + body_keep + meta_bot
    layout.setdefault("page_metadata", {})["total_reading_blocks"] = len(body_keep)
    _atomic_write_json(lpath, layout)


@app.post("/api/books/{book_id}/page/{pnum}/decode")
def api_decode_page_or_block(book_id: str, pnum: int, req: DecodeRequest):
    AMBIENT.note_activity(book_id)
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    layout = ensure_page_layout(book_id, pnum, force=False)
    dec_cfg = DecoderConfig(ollama_url=req.ollama_url)
    decoder = DivideAndConquerDecoder(dec_cfg)
    if not decoder.online:
        raise HTTPException(status_code=503, detail=f"Ollama not reachable at {req.ollama_url}")

    cursor = BookCursor(book_id=book_id, output_dir=dirs["root"], decoder=decoder)

    # Targeted Single-Block Re-Decode (serialized VLM call + fresh locked read-modify-write so nothing is ever clobbered!)
    if req.block_id:
        short_id = req.block_id.split(":")[-1]
        target_blk = next((b for b in layout["blocks"] if b["id"] == short_id), None)
        if not target_blk:
            raise HTTPException(status_code=404, detail=f"Block {req.block_id} not found in layout")

        JOBS.log(f"Re-decoding single block {pid}:{short_id} ({target_blk['role']})...")
        dpath = dirs["decoded"] / f"decoded_{pid}.json"
        if not dpath.exists():
            # Decode full page first if no decoded doc exists yet
            with _VLM_DECODE_LOCK:
                page_doc = cursor.read_page(pnum, layout, force=True)
            JOBS.log(f"Decoded full {pid} -> printed p.{page_doc.get('printed_page')}")
            return {"ok": True, "decoded": page_doc, "markdown": render_page_markdown(page_doc)}

        # Snapshot hints under page lock, then run VLM serialized so concurrent clicks never fight Ollama
        with get_page_lock(book_id, pnum):
            snap_doc = json.loads(dpath.read_text(encoding="utf-8"))
        hi_path = Path(layout["page_metadata"]["highres_path"])
        with _VLM_DECODE_LOCK:
            with Image.open(hi_path) as hi_img:
                hints = cursor._build_cursor_hints(snap_doc.get("printed_page") or pnum)
                if snap_doc.get("running_headers"):
                    hints["breadcrumb_str"] = " > ".join(snap_doc["running_headers"])
                else:
                    # Never inherit stale cursor_state.json breadcrumb from an unrelated page (e.g., p-158 on p-1/p-2)
                    hints["breadcrumb_str"] = f"{book_id.upper()} p.{snap_doc.get('printed_page') or pnum}"
                hints["prev_tail"] = ""
                dec = decoder.decode_block(hi_img, target_blk, hints, dirs["assets"], pid)
                # Normalize newly decoded block (e.g. 2-space aligned borderless table -> GFM pipes!)
                _tmp_norm = {"role": target_blk["role"], **dec}
                if normalize_decoded_block(_tmp_norm):
                    dec["content"] = _tmp_norm.get("content", dec.get("content", ""))
                    if "structured_kv" in _tmp_norm:
                        dec["structured_kv"] = _tmp_norm["structured_kv"]

        # Re-read the FRESHEST decoded_p-*.json under page lock and merge ONLY this block!
        full_id = f"{pid}:{short_id}"
        eff_role = dec.get("visual_type") if (target_blk["role"] == "illustration" and dec.get("visual_type") in ("diagram", "map")) else target_blk["role"]
        canon_patch_info: Optional[dict[str, Any]] = None
        with get_page_lock(book_id, pnum):
            page_doc = json.loads(dpath.read_text(encoding="utf-8"))
            replaced = False
            old_content = ""
            for i, b in enumerate(page_doc.get("blocks", [])):
                if b["id"] == full_id or b["id"].endswith(f":{short_id}"):
                    old_content = b.get("content") or ""
                    page_doc["blocks"][i] = {
                        **b,
                        **dec,
                        "role": eff_role,
                        "bbox": target_blk["bbox"],
                        "highres_bbox": target_blk["meta"]["highres_bbox"],
                        "orientation_deg": target_blk.get("orientation_deg", 0),
                        "needs_reocr": False,
                    }
                    replaced = True
                    break
            if not replaced and target_blk["role"] not in ("running_header", "page_number", "noise"):
                page_doc.setdefault("blocks", []).append(
                    {
                        "id": full_id,
                        "role": eff_role,
                        "reading_order": target_blk.get("reading_order") or (len(page_doc["blocks"]) + 1),
                        "bbox": target_blk["bbox"],
                        "highres_bbox": target_blk["meta"]["highres_bbox"],
                        "orientation_deg": target_blk.get("orientation_deg", 0),
                        "breadcrumb": page_doc.get("running_headers", []),
                        "citation": {
                            "book_id": book_id,
                            "pdf_page": pnum,
                            "printed_page": page_doc.get("printed_page"),
                            "running_headers": page_doc.get("running_headers", []),
                        },
                        "needs_reocr": False,
                        **dec,
                    }
                )
                page_doc["blocks"].sort(key=lambda b: b.get("reading_order") or 9999)

            # Respect Canonical Raw MD lock (NEVER silently obliterate manual Raw MD edits!)
            if page_doc.get("canonical_markdown"):
                if req.canonical_action == "reset":
                    page_doc.pop("canonical_markdown", None)
                    canon_patch_info = {"action": "reset", "patched": True}
                elif req.canonical_action == "patch":
                    updated_cm, ok_p, reason_p = patch_block_in_canonical_markdown(
                        page_doc["canonical_markdown"], old_content, dec.get("content") or "", role=eff_role
                    )
                    if ok_p:
                        page_doc["canonical_markdown"] = updated_cm
                    canon_patch_info = {"action": "patch", "patched": ok_p, "reason": reason_p}
                else:
                    canon_patch_info = {"action": "keep", "patched": False}

            page_doc["layout_dirty"] = any(b.get("needs_reocr") for b in page_doc.get("blocks", []))
            page_doc.pop("polished_markdown", None)
            page_doc.pop("polish_stats", None)
            _atomic_write_json(dpath, page_doc)
        JOBS.log(f"Re-decoded {pid}:{short_id} cleanly ({len(dec.get('content', ''))} chars).")
        return {
            "ok": True,
            "decoded": page_doc,
            "markdown": render_page_markdown(page_doc),
            "canonical_patch": canon_patch_info,
        }

    # Incremental Re-OCR: decode ONLY new, undecoded, moved/resized, or role-changed blocks using current saved layout!
    dpath = dirs["decoded"] / f"decoded_{pid}.json"
    if req.only_changed and dpath.exists():
        body_blks = [b for b in layout["blocks"] if b["role"] not in ("running_header", "page_number", "noise")]
        body_blks.sort(key=lambda b: b.get("reading_order") or 9999)

        with get_page_lock(book_id, pnum):
            snap_doc = json.loads(dpath.read_text(encoding="utf-8"))
        prev_by_id = {b["id"].split(":")[-1]: b for b in snap_doc.get("blocks", [])}

        to_decode = []
        for lb in body_blks:
            prev = prev_by_id.get(lb["id"])
            is_missing = not prev or not (prev.get("content") or "").strip()
            geom_diff = bool(prev) and (
                prev.get("bbox") != lb["bbox"]
                or _highres_bbox_changed(prev.get("highres_bbox"), lb["meta"]["highres_bbox"])
            )
            role_diff = bool(prev) and (prev.get("role") != lb["role"]) and not (
                lb["role"] == "illustration" and prev.get("role") in ("diagram", "map")
            )
            orient_diff = bool(prev) and ((prev.get("orientation_deg") or 0) != (lb.get("orientation_deg") or 0))
            content_mismatch = _block_role_content_mismatch(lb["role"], prev)
            if is_missing or bool((prev or {}).get("needs_reocr")) or geom_diff or role_diff or orient_diff or content_mismatch:
                to_decode.append(lb)

        if not to_decode:
            with get_page_lock(book_id, pnum):
                snap_doc["layout_dirty"] = False
                _atomic_write_json(dpath, snap_doc)
            JOBS.log(f"No new/changed blocks on {pid} (0/{len(body_blks)} needed OCR).")
            return {
                "ok": True,
                "decoded": snap_doc,
                "markdown": render_page_markdown(snap_doc),
                "decoded_count": 0,
                "skipped_count": len(body_blks),
            }

        JOBS.log(f"Decoding {len(to_decode)}/{len(body_blks)} new/changed blocks on {pid} (skipping {len(body_blks) - len(to_decode)} unchanged)...")
        hi_path = Path(layout["page_metadata"]["highres_path"])
        fresh_results: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        with _VLM_DECODE_LOCK:
            with Image.open(hi_path) as hi_img:
                hints = cursor._build_cursor_hints(snap_doc.get("printed_page") or pnum)
                if snap_doc.get("running_headers"):
                    hints["breadcrumb_str"] = " > ".join(snap_doc["running_headers"])
                else:
                    # Never inherit stale cursor_state.json breadcrumb from an unrelated page
                    hints["breadcrumb_str"] = f"{book_id.upper()} p.{snap_doc.get('printed_page') or pnum}"
                hints["prev_tail"] = ""
                for lb in to_decode:
                    dec = decoder.decode_block(hi_img, lb, hints, dirs["assets"], pid)
                    _tmp_norm = {"role": lb["role"], **dec}
                    if normalize_decoded_block(_tmp_norm):
                        dec["content"] = _tmp_norm.get("content", dec.get("content", ""))
                        if "structured_kv" in _tmp_norm:
                            dec["structured_kv"] = _tmp_norm["structured_kv"]
                    fresh_results[lb["id"]] = (lb, dec)

        with get_page_lock(book_id, pnum):
            page_doc = json.loads(dpath.read_text(encoding="utf-8"))
            cur_by_id = {b["id"].split(":")[-1]: b for b in page_doc.get("blocks", [])}
            merged_blocks = []
            for lb in body_blks:
                sid = lb["id"]
                full_id = f"{pid}:{sid}"
                if sid in fresh_results:
                    _, dec = fresh_results[sid]
                    eff_role = dec.get("visual_type") if (lb["role"] == "illustration" and dec.get("visual_type") in ("diagram", "map")) else lb["role"]
                    prev = cur_by_id.get(sid) or {}
                    merged_blocks.append(
                        {
                            "breadcrumb": page_doc.get("running_headers", []),
                            "citation": {
                                "book_id": book_id,
                                "pdf_page": pnum,
                                "printed_page": page_doc.get("printed_page"),
                                "running_headers": page_doc.get("running_headers", []),
                            },
                            **prev,
                            **dec,
                            "id": full_id,
                            "role": eff_role,
                            "reading_order": lb["reading_order"],
                            "bbox": lb["bbox"],
                            "highres_bbox": lb["meta"]["highres_bbox"],
                            "orientation_deg": lb.get("orientation_deg", 0),
                            "needs_reocr": False,
                        }
                    )
                else:
                    prev = cur_by_id.get(sid)
                    if prev:
                        merged_blocks.append(
                            {
                                **prev,
                                "reading_order": lb["reading_order"],
                                "needs_reocr": False,
                            }
                        )
            page_doc["blocks"] = merged_blocks
            page_doc["layout_dirty"] = False
            page_doc.pop("polished_markdown", None)
            page_doc.pop("polish_stats", None)
            canon_patch_info: Optional[dict[str, Any]] = None
            if page_doc.get("canonical_markdown"):
                if req.canonical_action == "reset":
                    page_doc.pop("canonical_markdown", None)
                    canon_patch_info = {"action": "reset", "patched": True}
                elif req.canonical_action == "patch":
                    cm = page_doc["canonical_markdown"]
                    patched_n = 0
                    missed_ids: list[str] = []
                    for sid, (lb_p, dec_p) in fresh_results.items():
                        prev_c = (cur_by_id.get(sid) or {}).get("content") or ""
                        new_c = dec_p.get("content") or ""
                        cm, ok_p, _rp = patch_block_in_canonical_markdown(cm, prev_c, new_c, role=lb_p["role"])
                        if ok_p:
                            patched_n += 1
                        else:
                            missed_ids.append(sid)
                    page_doc["canonical_markdown"] = cm
                    canon_patch_info = {"action": "patch", "patched_count": patched_n, "missed_ids": missed_ids}
                else:
                    canon_patch_info = {"action": "keep"}
            _atomic_write_json(dpath, page_doc)

        skipped = len(body_blks) - len(to_decode)
        JOBS.log(f"Done incremental {pid}: decoded {len(to_decode)} changed blocks (skipped {skipped} unchanged).")
        return {
            "ok": True,
            "decoded": page_doc,
            "markdown": render_page_markdown(page_doc),
            "decoded_count": len(to_decode),
            "skipped_count": skipped,
            "canonical_patch": canon_patch_info,
        }

    # Full single-page decode using current saved layout (serialized on VLM + locked write)
    existing_canonical = None
    if dpath.exists() and req.canonical_action != "reset":
        try:
            existing_canonical = json.loads(dpath.read_text(encoding="utf-8")).get("canonical_markdown")
        except Exception:
            existing_canonical = None
    JOBS.log(f"Decoding full {pid} ({layout['page_metadata']['total_reading_blocks']} blocks using saved layout)...")
    with _VLM_DECODE_LOCK:
        page_doc = cursor.read_page(pnum, layout, force=req.force)
    with get_page_lock(book_id, pnum):
        _sync_layout_after_coalesced_decode(book_id, pnum, layout, page_doc)
        for b in page_doc.get("blocks", []):
            b["needs_reocr"] = False
        if existing_canonical and req.canonical_action != "reset":
            page_doc["canonical_markdown"] = existing_canonical
        page_doc["layout_dirty"] = False
        _atomic_write_json(dpath, page_doc)
    JOBS.log(f"Done {pid} -> printed p.{page_doc.get('printed_page')} ({len(page_doc.get('blocks', []))} blocks).")
    return {"ok": True, "decoded": page_doc, "markdown": render_page_markdown(page_doc)}


@app.put("/api/books/{book_id}/page/{pnum}/review")
def api_set_review_status(book_id: str, pnum: int, req: ReviewStatusRequest):
    pid = f"p-{pnum}"
    with get_page_lock(book_id, pnum):
        rstate = load_review_state(book_id)
        cur = rstate.get(pid, {})
        cur["status"] = req.status
        if req.note is not None:
            cur["note"] = req.note
        rstate[pid] = cur
        save_review_state(book_id, rstate)
    return {"ok": True, "page_id": pid, "review": cur}


@app.post("/api/books/{book_id}/page/{pnum}/clear-reocr")
def api_clear_reocr_queue(book_id: str, pnum: int, req: ClearReocrRequest):
    """
    Dismisses/cancels pending `needs_reocr` flags for specific block(s) or the whole page
    (syncing each dismissed block's role/bbox/orientation from layout into decoded JSON so
    changing a block's type or nudging a box does NOT force an unwanted re-OCR!).
    """
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    dpath = dirs["decoded"] / f"decoded_{pid}.json"
    if not dpath.exists():
        raise HTTPException(status_code=404, detail="Page has not been decoded yet")
    layout = ensure_page_layout(book_id, pnum, force=False)
    layout_by_short = {b["id"]: b for b in layout.get("blocks", []) if b.get("id")}
    target_shorts = {bid.split(":")[-1] for bid in (req.block_ids or []) if bid}

    cleared = 0
    with get_page_lock(book_id, pnum):
        page_doc = json.loads(dpath.read_text(encoding="utf-8"))
        for b in page_doc.get("blocks", []):
            sid = b["id"].split(":")[-1]
            if target_shorts and sid not in target_shorts:
                continue
            lb = layout_by_short.get(sid)
            if lb:
                b["role"] = lb["role"]
                b["bbox"] = lb["bbox"]
                b["highres_bbox"] = lb["meta"]["highres_bbox"]
                b["orientation_deg"] = lb.get("orientation_deg", 0)
            b["needs_reocr"] = False
            b["reocr_suppressed"] = True
            cleared += 1
        page_doc["layout_dirty"] = any(b.get("needs_reocr") for b in page_doc.get("blocks", []))
        _atomic_write_json(dpath, page_doc)
    JOBS.log(f"Dismissed {cleared} pending re-OCR block(s) on {pid} (kept existing text).")
    return {
        "ok": True,
        "cleared_count": cleared,
        "decoded": page_doc,
        "markdown": render_page_markdown(page_doc),
    }


@app.put("/api/books/{book_id}/page/{pnum}/content")
def api_save_content(book_id: str, pnum: int, req: ContentSaveRequest):
    with get_page_lock(book_id, pnum):
        return _save_content_locked(book_id, pnum, req)


def _save_content_locked(book_id: str, pnum: int, req: ContentSaveRequest):
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    dpath = dirs["decoded"] / f"decoded_{pid}.json"
    if not dpath.exists():
        raise HTTPException(status_code=404, detail="Page has not been decoded yet")

    page_doc = json.loads(dpath.read_text(encoding="utf-8"))
    if req.printed_page is not None:
        page_doc["printed_page"] = req.printed_page
    if req.running_headers is not None:
        page_doc["running_headers"] = req.running_headers

    edits_by_id = {b["id"]: b for b in req.blocks}
    any_block_changed = False
    changed_diffs: list[tuple[str, str, str, str]] = []  # (block_id, old_content, new_content, role)
    for blk in page_doc.get("blocks", []):
        if blk["id"] in edits_by_id:
            ed = edits_by_id[blk["id"]]
            changed_this = False
            old_c = blk.get("content", "")
            if "content" in ed and ed["content"] != old_c:
                blk["content"] = ed["content"]
                changed_this = True
            if "role" in ed and ed["role"] != blk.get("role"):
                blk["role"] = ed["role"]
                changed_this = True
            if changed_this:
                blk["human_edited"] = True
                if blk.get("role") == "table" and "|" in (blk.get("content") or ""):
                    _, st_tbl = DivideAndConquerDecoder._merge_markdown_table_slices([blk["content"]])
                    blk["structured_table"] = st_tbl
                any_block_changed = True
                changed_diffs.append((blk["id"], old_c, blk.get("content", ""), blk.get("role", "paragraph")))

    page_doc["human_edited"] = True
    canon_patch_info: Optional[dict[str, Any]] = None
    if req.canonical_markdown is not None:
        page_doc["canonical_markdown"] = req.canonical_markdown
        # Manual Canonical Raw MD supersedes any AI Polish overlay
        page_doc.pop("polished_markdown", None)
        page_doc.pop("polish_stats", None)
    elif req.canonical_action == "reset":
        page_doc.pop("canonical_markdown", None)
        canon_patch_info = {"action": "reset", "patched": True}
    elif page_doc.get("canonical_markdown") and changed_diffs:
        if req.canonical_action == "patch":
            cm = page_doc["canonical_markdown"]
            patched_n = 0
            missed_ids: list[str] = []
            for bid, old_c, new_c, role in changed_diffs:
                cm, ok_p, _rp = patch_block_in_canonical_markdown(cm, old_c, new_c, role=role)
                if ok_p:
                    patched_n += 1
                else:
                    missed_ids.append(bid)
            page_doc["canonical_markdown"] = cm
            canon_patch_info = {"action": "patch", "patched_count": patched_n, "missed_ids": missed_ids}
        else:
            # Safe default: NEVER silently obliterate manual Canonical Raw MD edits when saving blocks!
            canon_patch_info = {"action": "keep"}

    if req.polished_markdown is not None:
        page_doc["polished_markdown"] = req.polished_markdown
    elif any_block_changed:
        # Clear AI Polish overlay only (NOT canonical_markdown!) when underlying blocks change
        page_doc.pop("polished_markdown", None)
        page_doc.pop("polish_stats", None)
    _atomic_write_json(dpath, page_doc)

    if req.review_status is not None or req.review_note is not None:
        rstate = load_review_state(book_id)
        cur = rstate.get(pid, {})
        if req.review_status is not None:
            cur["status"] = req.review_status
        if req.review_note is not None:
            cur["note"] = req.review_note
        rstate[pid] = cur
        save_review_state(book_id, rstate)

    return {
        "ok": True,
        "decoded": page_doc,
        "markdown": render_page_markdown(page_doc),
        "canonical_patch": canon_patch_info,
    }


@app.delete("/api/books/{book_id}/page/{pnum}/canonical")
def api_reset_canonical_markdown(book_id: str, pnum: int):
    """Explicitly discards the Canonical Raw MD override and re-derives Raw MD cleanly from blocks[]."""
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    dpath = dirs["decoded"] / f"decoded_{pid}.json"
    if not dpath.exists():
        raise HTTPException(status_code=404, detail="Page has not been decoded yet")
    with get_page_lock(book_id, pnum):
        page_doc = json.loads(dpath.read_text(encoding="utf-8"))
        page_doc.pop("canonical_markdown", None)
        _atomic_write_json(dpath, page_doc)
    return {"ok": True, "decoded": page_doc, "markdown": render_page_markdown(page_doc)}


@app.post("/api/books/{book_id}/page/{pnum}/merge-table-blocks")
def api_merge_table_blocks(book_id: str, pnum: int, req: MergeTableBlocksRequest):
    """
    Merges 2+ split table blocks on a page cleanly in `decoded_p-*.json` (and removes absorbed
    siblings from `layout_p-*.json`), deduplicating repeated slice headers via fuzzy header matching!
    """
    if len(req.block_ids) < 2:
        raise HTTPException(status_code=400, detail="Select at least 2 table blocks to merge.")
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    dpath = dirs["decoded"] / f"decoded_{pid}.json"
    lpath = dirs["layouts"] / f"layout_{pid}.json"
    if not dpath.exists():
        raise HTTPException(status_code=404, detail="Page has not been decoded yet")

    want_short = {bid.split(":")[-1] for bid in req.block_ids}
    with get_page_lock(book_id, pnum):
        page_doc = json.loads(dpath.read_text(encoding="utf-8"))
        blocks = page_doc.get("blocks") or []
        picked = [b for b in blocks if b["id"].split(":")[-1] in want_short]
        if len(picked) < 2:
            raise HTTPException(status_code=400, detail="Could not find at least 2 matching blocks on this page.")

        slices = [b.get("content") or "" for b in picked if (b.get("content") or "").strip()]
        merged_md, structured = DivideAndConquerDecoder._merge_markdown_table_slices(slices)
        keep_short = picked[0]["id"].split(":")[-1]
        drop_shorts = {b["id"].split(":")[-1] for b in picked[1:]}

        new_blocks = []
        ord_i = 0
        for b in blocks:
            sid = b["id"].split(":")[-1]
            if sid in drop_shorts:
                continue
            ord_i += 1
            if sid == keep_short:
                b = {
                    **b,
                    "role": "table",
                    "content": merged_md,
                    "structured_table": structured,
                    "human_edited": True,
                    "reading_order": ord_i,
                }
            else:
                b = {**b, "reading_order": ord_i}
            new_blocks.append(b)
        page_doc["blocks"] = new_blocks
        page_doc["human_edited"] = True
        page_doc.pop("polished_markdown", None)
        page_doc.pop("polish_stats", None)
        _atomic_write_json(dpath, page_doc)

        if lpath.exists():
            layout = json.loads(lpath.read_text(encoding="utf-8"))
            new_lblocks = []
            lord = 0
            for lb in layout.get("blocks") or []:
                if lb["id"] in drop_shorts:
                    continue
                if lb["id"] == keep_short:
                    lb = {**lb, "role": "table"}
                if lb.get("role") not in ("running_header", "page_number", "noise"):
                    lord += 1
                    lb["reading_order"] = lord
                new_lblocks.append(lb)
            layout["blocks"] = new_lblocks
            layout.setdefault("page_metadata", {})["total_reading_blocks"] = lord
            layout["page_metadata"]["human_edited_layout"] = True
            _atomic_write_json(lpath, layout)

    JOBS.log(f"Merged {len(picked)} table blocks into {pid}:{keep_short} (deduped repeated headers).")
    return {
        "ok": True,
        "merged_into": f"{pid}:{keep_short}",
        "merged_count": len(picked),
        "decoded": page_doc,
        "markdown": render_page_markdown(page_doc),
    }


@app.post("/api/books/{book_id}/page/{pnum}/polish")
def api_polish_page(book_id: str, pnum: int, req: PolishRequest):
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    dpath = dirs["decoded"] / f"decoded_{pid}.json"
    if not dpath.exists():
        raise HTTPException(status_code=404, detail="Page has not been decoded yet")

    with get_page_lock(book_id, pnum):
        snap_doc = json.loads(dpath.read_text(encoding="utf-8"))
    raw_md = render_page_markdown(snap_doc, use_polished=False)

    cli = OllamaClient(req.ollama_url, timeout_s=180)
    if not cli.is_reachable():
        raise HTTPException(status_code=503, detail=f"Ollama not reachable at {req.ollama_url}")
    model = cli.resolve_model(req.model, ["qwen2.5-coder:latest", "gemma4:latest"])

    JOBS.log(f"Polishing Markdown on {pid} via {model} (text-only, think=False)...")
    with _VLM_DECODE_LOCK:
        res = polish_page_markdown(raw_md, snap_doc, cli, model=model)
    if not res.get("ok"):
        JOBS.log(f"Polish rejected by safety guard on {pid}: {res.get('reason')}")
        raise HTTPException(status_code=422, detail=f"Polish safety guard rejected output: {res.get('reason')}")

    with get_page_lock(book_id, pnum):
        page_doc = json.loads(dpath.read_text(encoding="utf-8"))
        page_doc["polished_markdown"] = res["markdown"]
        page_doc["polish_stats"] = res["stats"]
        dpath.write_text(json.dumps(page_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    JOBS.log(
        f"Polished {pid} cleanly (fidelity={res['stats']['numeric_fidelity']*100:.1f}%, "
        f"chars {res['stats']['raw_chars']}->{res['stats']['polished_chars']})."
    )
    return {"ok": True, "decoded": page_doc, "markdown": res["markdown"], "stats": res["stats"]}


@app.delete("/api/books/{book_id}/page/{pnum}/polish")
def api_revert_polish(book_id: str, pnum: int):
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    dpath = dirs["decoded"] / f"decoded_{pid}.json"
    if not dpath.exists():
        raise HTTPException(status_code=404, detail="Page has not been decoded yet")
    with get_page_lock(book_id, pnum):
        page_doc = json.loads(dpath.read_text(encoding="utf-8"))
        page_doc.pop("polished_markdown", None)
        page_doc.pop("polish_stats", None)
        _atomic_write_json(dpath, page_doc)
    return {"ok": True, "decoded": page_doc, "markdown": render_page_markdown(page_doc, use_polished=False)}


@app.post("/api/books/{book_id}/page/{pnum}/rationalize")
def api_rationalize_page(book_id: str, pnum: int, req: RationalizeRequest):
    """
    Runs the Side-by-Side Visual Diff Rationalization Agent (clean original vs. scaled layout overlay +
    OpenCV uncovered-ink audit + gemma4 audit) to ask 'does this page make sense?' and propose
    human-confirmable fixes. Works BOTH post-OCR AND pre-OCR (layout-only pages)!
    """
    AMBIENT.note_activity(book_id)
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    lpath = dirs["layouts"] / f"layout_{pid}.json"
    layout = ensure_page_layout(book_id, pnum, force=False)
    dpath = dirs["decoded"] / f"decoded_{pid}.json"

    snap_doc = None
    if dpath.exists():
        with get_page_lock(book_id, pnum):
            snap_doc = json.loads(dpath.read_text(encoding="utf-8"))

    cli = OllamaClient(req.ollama_url, timeout_s=120)
    if not cli.is_reachable():
        raise HTTPException(status_code=503, detail=f"Ollama not reachable at {req.ollama_url}")
    model = cli.resolve_model(req.model, ["gemma4:latest", "qwen2.5-coder:latest"])

    work_path = Path(layout["page_metadata"].get("source_path") or "")
    work_img = None
    try:
        if work_path.exists():
            work_img = Image.open(work_path).convert("RGB")
        mode_lbl = "pre-OCR layout diff" if snap_doc is None else "visual diff + coherence audit"
        JOBS.log(f"Rationalizing {pid} via {model} ({mode_lbl})...")
        with _VLM_DECODE_LOCK:
            report = rationalize_page(
                layout,
                snap_doc,
                work_img,
                cli,
                model=model,
                ifttt_rules=load_ifttt_rules(IFTTT_RULES_PATH),
                book_id=book_id,
            )
    finally:
        if work_img is not None:
            work_img.close()

    page_doc = None
    with get_page_lock(book_id, pnum):
        if dpath.exists():
            page_doc = json.loads(dpath.read_text(encoding="utf-8"))
            page_doc["rationalization"] = report
            _atomic_write_json(dpath, page_doc)
        else:
            layout = ensure_page_layout(book_id, pnum, force=False)
            layout["visual_audit"] = report
            _atomic_write_json(lpath, layout)

    # Auto-flag unreviewed pages as `Needs Fix` when real issues are detected (never un-verifies human-verified pages)
    rstate = load_review_state(book_id)
    cur_rev = rstate.get(pid, {"status": "unreviewed", "note": ""})
    if req.auto_flag and not report.get("makes_sense") and cur_rev.get("status", "unreviewed") != "verified":
        cur_rev["status"] = "flagged"
        cur_rev["note"] = f"Visual Diff: {report.get('verdict', 'Issues detected')}"
        rstate[pid] = cur_rev
        save_review_state(book_id, rstate)

    JOBS.log(
        f"Rationalized {pid} ({report['elapsed_s']}s): makes_sense={report['makes_sense']}, "
        f"proposals={len(report.get('proposed_fixes') or [])}."
    )
    return {"ok": True, "rationalization": report, "layout": layout, "decoded": page_doc, "review": cur_rev}


@app.post("/api/books/{book_id}/page/{pnum}/rationalize/apply")
def api_apply_rationalization(book_id: str, pnum: int, req: RationalizeApplyRequest):
    """
    Applies ONLY user-approved rationalization fixes deterministically to `layout_p-*.json`
    (works both pre-OCR on layout-only pages AND post-OCR, syncing `decoded_p-*.json`).
    """
    AMBIENT.note_activity(book_id)
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    lpath = dirs["layouts"] / f"layout_{pid}.json"
    dpath = dirs["decoded"] / f"decoded_{pid}.json"

    with get_page_lock(book_id, pnum):
        layout = ensure_page_layout(book_id, pnum, force=False)
        page_doc = json.loads(dpath.read_text(encoding="utf-8")) if dpath.exists() else None
        rat_src = (page_doc.get("rationalization") if page_doc else None) or layout.get("visual_audit") or {}
        all_props = list(rat_src.get("proposed_fixes") or [])

        if req.fixes is not None:
            chosen = list(req.fixes)
        elif req.fix_indices is not None:
            chosen = [all_props[i] for i in req.fix_indices if 0 <= i < len(all_props)]
        else:
            chosen = all_props

        if not chosen:
            raise HTTPException(status_code=400, detail="No rationalization fixes selected to apply.")

        work_path = Path(layout["page_metadata"].get("source_path") or "")
        work_img = Image.open(work_path).convert("RGB") if work_path.exists() else None
        try:
            updated_blocks, force_reocr_ids, applied_log = apply_rationalization_fixes(layout, chosen, work_img=work_img)
        finally:
            if work_img is not None:
                work_img.close()

        save_res = _save_layout_locked(
            book_id,
            pnum,
            LayoutSaveRequest(
                blocks=updated_blocks,
                printed_page=(page_doc.get("printed_page") if page_doc else None),
            ),
            record_telemetry=False,
        )
        # Clear any pre-OCR visual_audit on layout after applying
        lay_now = save_res["layout"]
        if lay_now.pop("visual_audit", None) is not None:
            _atomic_write_json(lpath, lay_now)

        dec_now = None
        needs_decode_cnt = len(updated_blocks)
        if dpath.exists():
            dec_now = json.loads(dpath.read_text(encoding="utf-8"))
            force_set = set(force_reocr_ids)
            for b in dec_now.get("blocks", []):
                if b["id"].split(":")[-1] in force_set:
                    b["needs_reocr"] = True
            dec_now["layout_dirty"] = any(b.get("needs_reocr") for b in dec_now.get("blocks", []))
            dec_now.pop("rationalization", None)
            dec_now["last_rationalization_applied"] = {"applied": applied_log, "timestamp": int(time.time())}
            _atomic_write_json(dpath, dec_now)
            needs_decode_cnt = sum(1 for b in dec_now.get("blocks", []) if b.get("needs_reocr") or not (b.get("content") or "").strip())

    JOBS.log(f"Applied {len(applied_log)} rationalization fix(es) on {pid} ({needs_decode_cnt} block(s) ready for Decode Changed).")
    return {
        "ok": True,
        "applied": applied_log,
        "layout": lay_now,
        "decoded": dec_now,
        "markdown": render_page_markdown(dec_now) if dec_now else "",
        "needs_decode_count": needs_decode_cnt,
    }


@app.delete("/api/books/{book_id}/page/{pnum}/rationalize")
def api_dismiss_rationalization(book_id: str, pnum: int):
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    lpath = dirs["layouts"] / f"layout_{pid}.json"
    dpath = dirs["decoded"] / f"decoded_{pid}.json"
    page_doc = None
    with get_page_lock(book_id, pnum):
        if lpath.exists():
            lay = json.loads(lpath.read_text(encoding="utf-8"))
            if lay.pop("visual_audit", None) is not None:
                _atomic_write_json(lpath, lay)
        if dpath.exists():
            page_doc = json.loads(dpath.read_text(encoding="utf-8"))
            page_doc.pop("rationalization", None)
            _atomic_write_json(dpath, page_doc)
    return {"ok": True, "decoded": page_doc}


# ======================================================================
# Routes: Book Map, Pre-Reader, & Live Glossary
# ======================================================================
@app.get("/api/books/{book_id}/map")
def api_get_book_map(book_id: str):
    mpath = get_book_dirs(book_id)["root"] / "book_map.json"
    if not mpath.exists():
        return {"exists": False, "book_id": book_id, "chapters": [], "page_topics": {}, "page_anchors": []}
    data = json.loads(mpath.read_text(encoding="utf-8"))
    return {"exists": True, **data}


@app.get("/api/books/{book_id}/glossary")
def api_get_glossary(book_id: str):
    dirs = get_book_dirs(book_id)
    gpath = dirs["root"] / "glossary.json"
    mpath = dirs["root"] / "book_map.json"
    glossary: dict[str, str] = {}
    if mpath.exists():
        try:
            glossary.update(json.loads(mpath.read_text(encoding="utf-8")).get("seed_glossary") or {})
        except Exception:
            pass
    if gpath.exists():
        try:
            glossary.update(json.loads(gpath.read_text(encoding="utf-8")))
        except Exception:
            pass
    return {"book_id": book_id, "count": len(glossary), "glossary": glossary}


@app.get("/api/books/{book_id}/corpus")
def api_get_corpus_refs(book_id: str):
    dirs = get_book_dirs(book_id)
    cpath = dirs["root"] / "corpus_refs.json"
    saved = json.loads(cpath.read_text(encoding="utf-8")) if cpath.exists() else {"reference_books": [], "configured": False}

    available = []
    if WORKSPACE_DIR.exists():
        for wdir in sorted(WORKSPACE_DIR.iterdir()):
            if not wdir.is_dir() or wdir.name.lower() == book_id.lower():
                continue
            gpath = wdir / "glossary.json"
            mpath = wdir / "book_map.json"
            g_count = 0
            m_count = 0
            ch_count = 0
            if gpath.exists():
                try:
                    g_count = len(json.loads(gpath.read_text(encoding="utf-8")))
                except Exception:
                    pass
            if mpath.exists():
                try:
                    bm = json.loads(mpath.read_text(encoding="utf-8"))
                    g_count = max(g_count, len(bm.get("seed_glossary") or {}))
                    m_count = len(bm.get("index_metanyms") or {}) + len(bm.get("seed_metanyms") or {})
                    ch_count = len(bm.get("chapters") or [])
                except Exception:
                    pass
            if g_count > 0 or m_count > 0 or ch_count > 0:
                available.append(
                    {
                        "book_id": wdir.name.lower(),
                        "glossary_terms": g_count,
                        "metanyms": m_count,
                        "chapters": ch_count,
                    }
                )
    return {
        "book_id": book_id,
        "configured": bool(saved.get("configured", False)),
        "reference_books": saved.get("reference_books") or [],
        "available_books": available,
    }


@app.put("/api/books/{book_id}/corpus")
def api_save_corpus_refs(book_id: str, req: CorpusRefsRequest):
    dirs = get_book_dirs(book_id)
    cpath = dirs["root"] / "corpus_refs.json"
    clean_refs = sorted({b.strip().lower() for b in req.reference_books if b.strip() and b.strip().lower() != book_id.lower()})
    payload = {"reference_books": clean_refs, "configured": req.configured}
    cpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"ok": True, **payload}


@app.post("/api/books/{book_id}/preread")
def api_start_preread(book_id: str, req: PreReadRequest):
    pdf = get_book_pdf(book_id)
    total = get_book_page_count(book_id)

    def worker():
        pr = BookPreReader(pdf_path=pdf, book_id=book_id, vlm_url=req.vlm_url, log_fn=JOBS.log)
        toc_p = parse_page_spec(req.toc, max_page=total) if req.toc else None
        gloss_p = parse_page_spec(req.glossary, max_page=total) if req.glossary else None
        idx_p = parse_page_spec(req.index, max_page=total) if req.index else None
        bmap = pr.run(
            toc_pages=toc_p,
            glossary_pages=gloss_p,
            index_pages=idx_p,
            force=req.force,
            stop_event=JOBS.stop_event,
        )
        with JOBS.lock:
            JOBS.state["completed"] = JOBS.state["total"]
        JOBS.log(
            f"Pre-Read ready: {bmap['stats']['chapters']} chapters, "
            f"{bmap['stats']['glossary_terms']} glossary terms, "
            f"{bmap['stats']['indexed_pages']} indexed pages."
        )

    started = JOBS.start(worker, mode="preread", book_id=book_id, total=1)
    if not started:
        raise HTTPException(status_code=409, detail="Another job is already running. Stop it first.")
    return {"ok": True, "job": JOBS.snapshot()}


# ======================================================================
# Routes: Background Batch / Chapter / Autorun Jobs & Rebuild Index
# ======================================================================
def _is_page_human_protected(book_id: str, pnum: int, rstate: Optional[dict[str, Any]] = None) -> tuple[bool, str]:
    """Returns `(is_protected, reason)` if page is verified, has human-edited OCR, or has human-edited layout."""
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    rs = rstate if rstate is not None else load_review_state(book_id)
    if (rs.get(pid) or {}).get("status") == "verified":
        return True, "verified"
    lpath = dirs["layouts"] / f"layout_{pid}.json"
    if lpath.exists():
        try:
            lmeta = (json.loads(lpath.read_text(encoding="utf-8")) or {}).get("page_metadata") or {}
            if lmeta.get("human_edited_layout"):
                return True, "human_edited_layout"
        except Exception:
            pass
    dpath = dirs["decoded"] / f"decoded_{pid}.json"
    if dpath.exists():
        try:
            if (json.loads(dpath.read_text(encoding="utf-8")) or {}).get("human_edited"):
                return True, "human_edited_ocr"
        except Exception:
            pass
    return False, ""


@app.get("/api/books/{book_id}/refresh-unedited-preview")
def api_refresh_unedited_preview(book_id: str, pages: Optional[str] = None):
    """Dry-run count of refreshable vs. human-protected pages before running `refresh_unedited_layouts`."""
    total_book_pages = get_book_page_count(book_id)
    page_list = parse_page_spec(pages, max_page=total_book_pages) if pages else list(range(1, total_book_pages + 1))
    page_list = page_list or []
    rstate = load_review_state(book_id)
    protected: list[str] = []
    refreshable: list[int] = []
    for pnum in page_list:
        is_prot, _reason = _is_page_human_protected(book_id, pnum, rstate)
        if is_prot:
            protected.append(f"p-{pnum}")
        else:
            refreshable.append(pnum)
    return {
        "ok": True,
        "book_id": book_id,
        "total_selected": len(page_list),
        "refreshable_count": len(refreshable),
        "protected_count": len(protected),
        "protected_sample": protected[:12],
    }


@app.post("/api/jobs/start")
def api_start_job(req: JobStartRequest):
    total_book_pages = get_book_page_count(req.book_id)
    if req.chapter:
        mpath = get_book_dirs(req.book_id)["root"] / "book_map.json"
        if not mpath.exists():
            raise HTTPException(status_code=400, detail="Run Pre-Read Map first before selecting a chapter.")
        bmap = json.loads(mpath.read_text(encoding="utf-8"))
        q = req.chapter.strip().lower()
        ch = next((c for c in bmap.get("chapters", []) if q in c.get("title", "").lower()), None)
        if not ch:
            raise HTTPException(status_code=404, detail=f"Chapter '{req.chapter}' not found in book_map.json")
        page_list = list(range(max(1, int(ch["pdf_start"])), min(total_book_pages, int(ch["pdf_end"])) + 1))
    elif req.pages:
        page_list = parse_page_spec(req.pages, max_page=total_book_pages) or []
    else:
        end_p = min(total_book_pages, req.end_page or total_book_pages)
        page_list = list(range(max(1, req.start_page), end_p + 1))

    if not page_list:
        raise HTTPException(status_code=400, detail="No valid pages selected")

    def worker():
        dirs = get_book_dirs(req.book_id)
        JOBS.log(f"Starting {req.mode} on {req.book_id} ({len(page_list)} pages: {page_list[0]}..{page_list[-1]})")

        decoder = None
        cursor = None
        audit_cli = None
        audit_model = "gemma4:latest"
        active_ifttt = load_ifttt_rules(IFTTT_RULES_PATH)
        if req.mode == "visual_audit":
            audit_cli = OllamaClient(req.ollama_url, timeout_s=120)
            if not audit_cli.is_reachable():
                raise RuntimeError(f"Ollama VLM server not reachable at {req.ollama_url}")
            audit_model = audit_cli.resolve_model("gemma4:latest", ["gemma4:latest", "qwen2.5-coder:latest"])
            JOBS.log(f"Connected Visual Diff Auditor on {req.ollama_url} ({audit_model}, think=False)")
        elif req.mode not in ("layout_only", "refresh_unedited_layouts"):
            decoder = DivideAndConquerDecoder(DecoderConfig(ollama_url=req.ollama_url, enable_thinking=False))
            if not decoder.online:
                raise RuntimeError(f"Ollama VLM server not reachable at {req.ollama_url}")
            cursor = BookCursor(book_id=req.book_id, output_dir=dirs["root"], decoder=decoder)
            if req.pre_ocr_visual_diff:
                audit_cli = decoder.client
                audit_model = decoder.vision_model
            JOBS.log(
                f"Connected VLM {req.ollama_url} ({decoder.ocr_model} / {decoder.vision_model}, "
                f"think=False, pre_ocr_diff={req.pre_ocr_visual_diff})"
            )

        error_count = 0
        def _is_infra_error(exc: Exception) -> bool:
            msg = str(exc).lower()
            if isinstance(exc, (ConnectionError, TimeoutError)):
                return True
            return any(
                tok in msg
                for tok in (
                    "httpconnectionpool",
                    "max retries exceeded",
                    "connection refused",
                    "actively refused",
                    "read timed out",
                    "connect timeout",
                    "502 bad gateway",
                    "503 service unavailable",
                    "504 gateway",
                )
            )

        idx = 0
        while idx < len(page_list):
            pnum = page_list[idx]
            if JOBS.stop_event.is_set():
                JOBS.log(f"Paused cleanly before p-{pnum}.")
                break
            with JOBS.lock:
                JOBS.state["current_page"] = pnum

            pid = f"p-{pnum}"
            try:
                if req.mode == "refresh_unedited_layouts":
                    is_prot, prot_reason = _is_page_human_protected(req.book_id, pnum)
                    if is_prot:
                        JOBS.log(f"Protected {pid} ({prot_reason} lock preserved; skipped)")
                    else:
                        with get_page_lock(req.book_id, pnum):
                            layout = ensure_page_layout(req.book_id, pnum, force=True)
                            dpath = dirs["decoded"] / f"decoded_{pid}.json"
                            if dpath.exists():
                                existing = json.loads(dpath.read_text(encoding="utf-8"))
                                existing["layout_dirty"] = True
                                _atomic_write_json(dpath, existing)
                        pm = layout["page_metadata"]
                        JOBS.log(f"Refreshed unedited {pid}: {pm['page_type']} (blocks={pm['total_reading_blocks']})")
                elif req.mode == "visual_audit":
                    is_prot, prot_reason = _is_page_human_protected(req.book_id, pnum)
                    if is_prot:
                        JOBS.log(f"Protected {pid} ({prot_reason} lock preserved; skipped)")
                    else:
                        layout = ensure_page_layout(req.book_id, pnum, force=False)
                        lpath = dirs["layouts"] / f"layout_{pid}.json"
                        dpath = dirs["decoded"] / f"decoded_{pid}.json"
                        snap_doc = json.loads(dpath.read_text(encoding="utf-8")) if dpath.exists() else None
                        work_path = Path(layout["page_metadata"].get("source_path") or "")
                        work_img = Image.open(work_path).convert("RGB") if work_path.exists() else None
                        try:
                            with _VLM_DECODE_LOCK:
                                rep = rationalize_page(
                                    layout,
                                    snap_doc,
                                    work_img,
                                    audit_cli,
                                    model=audit_model,
                                    ifttt_rules=active_ifttt,
                                    book_id=req.book_id,
                                )
                        finally:
                            if work_img is not None:
                                work_img.close()
                        with get_page_lock(req.book_id, pnum):
                            if dpath.exists():
                                cur_doc = json.loads(dpath.read_text(encoding="utf-8"))
                                cur_doc["rationalization"] = rep
                                _atomic_write_json(dpath, cur_doc)
                            else:
                                layout["visual_audit"] = rep
                                _atomic_write_json(lpath, layout)
                        has_real_issue = (not rep.get("makes_sense")) and bool(rep.get("proposed_fixes") or rep.get("issues"))
                        if has_real_issue:
                            rstate = load_review_state(req.book_id)
                            if (rstate.get(pid) or {}).get("status") != "verified":
                                rstate[pid] = {
                                    "status": "flagged",
                                    "note": f"Visual Diff: {rep.get('verdict', 'Layout defect detected')}",
                                }
                                save_review_state(req.book_id, rstate)
                        JOBS.log(
                            f"Visual Diff {pid} ({rep['elapsed_s']}s): "
                            f"ok={not has_real_issue}, fixes={len(rep.get('proposed_fixes') or [])}"
                        )
                else:
                    layout = ensure_page_layout(req.book_id, pnum, force=False)
                    pm = layout["page_metadata"]

                    if req.mode == "layout_only":
                        JOBS.log(f"Layout {pid}: {pm['page_type']} (rot={pm['body_rotation_deg']}°, blocks={pm['total_reading_blocks']})")
                    else:
                        dpath = dirs["decoded"] / f"decoded_{pid}.json"
                        needs_redecode = req.force or not dpath.exists()
                        if dpath.exists() and not req.force:
                            existing = json.loads(dpath.read_text(encoding="utf-8"))
                            if existing.get("layout_dirty"):
                                needs_redecode = True
                                JOBS.log(f"Re-decoding {pid} (layout edited since last OCR)...")
                            elif existing.get("human_edited"):
                                JOBS.log(f"Skip {pid} (human-edited lock preserved)")
                                cursor._advance_cursor_from_decoded_page(existing)
                            else:
                                JOBS.log(f"Cached {pid} (already decoded)")
                                cursor._advance_cursor_from_decoded_page(existing)
                        if needs_redecode and req.pre_ocr_visual_diff and audit_cli is not None:
                            # Pre-OCR Side-by-Side Visual Diff Gate: catch broken tables/roles BEFORE slow OCR!
                            is_prot, _ = _is_page_human_protected(req.book_id, pnum)
                            if not is_prot:
                                work_path = Path(layout["page_metadata"].get("source_path") or "")
                                work_img = Image.open(work_path).convert("RGB") if work_path.exists() else None
                                try:
                                    rep = rationalize_page(
                                        layout,
                                        None,
                                        work_img,
                                        audit_cli,
                                        model=audit_model,
                                        ifttt_rules=active_ifttt,
                                        book_id=req.book_id,
                                    )
                                finally:
                                    if work_img is not None:
                                        work_img.close()
                                # Gate only blocks OCR when a concrete proposed fix OR deterministic geometry alert exists!
                                if (not rep.get("makes_sense")) and (rep.get("proposed_fixes") or (rep.get("flow_audit") or {}).get("energy", 0) > 0):
                                    lpath = dirs["layouts"] / f"layout_{pid}.json"
                                    with get_page_lock(req.book_id, pnum):
                                        layout["visual_audit"] = rep
                                        _atomic_write_json(lpath, layout)
                                    rstate = load_review_state(req.book_id)
                                    rstate[pid] = {
                                        "status": "flagged",
                                        "note": f"Pre-OCR Visual Diff (OCR skipped): {rep.get('verdict', 'Fix layout first')}",
                                    }
                                    save_review_state(req.book_id, rstate)
                                    JOBS.log(
                                        f"Pre-OCR Gate FLAGGED {pid} ({rep['elapsed_s']}s, {len(rep.get('proposed_fixes') or [])} fixes) — skipped slow OCR!"
                                    )
                                    needs_redecode = False
                        if needs_redecode:
                            JOBS.log(f"Decoding {pid} ({pm['total_reading_blocks']} blocks, rot={pm['body_rotation_deg']}°)...")
                            pdoc = cursor.read_page(pnum, layout, force=True)
                            _sync_layout_after_coalesced_decode(req.book_id, pnum, layout, pdoc)
                            pdoc["layout_dirty"] = False
                            if req.auto_polish:
                                raw_md = render_page_markdown(pdoc, use_polished=False)
                                pres = polish_page_markdown(raw_md, pdoc, decoder.client, model=decoder.vision_model)
                                if pres.get("ok"):
                                    pdoc["polished_markdown"] = pres["markdown"]
                                    pdoc["polish_stats"] = pres["stats"]
                                    JOBS.log(f"Auto-polished {pid} (fidelity={pres['stats']['numeric_fidelity']*100:.1f}%)")
                            _atomic_write_json(dpath, pdoc)
                            JOBS.log(f"Done {pid} -> printed p.{pdoc.get('printed_page')} | glossary={len(cursor.state.live_glossary)} terms")
            except Exception as exc:
                if _is_infra_error(exc) and (decoder is not None or audit_cli is not None):
                    JOBS.log(
                        f"CIRCUIT BREAKER on {pid}: LAN VLM unreachable ({exc}). "
                        "NOT flagging page! Waiting up to 60s for host recovery..."
                    )
                    recovered = False
                    probe_cli = decoder.client if decoder is not None else audit_cli
                    for _wait in range(6):
                        if JOBS.stop_event.is_set():
                            break
                        time.sleep(10)
                        if probe_cli.is_reachable():
                            recovered = True
                            JOBS.log(f"VLM recovered at {req.ollama_url}! Retrying {pid}...")
                            break
                    if recovered:
                        continue  # Retry same page without incrementing idx!
                    JOBS.log(f"Circuit breaker paused job cleanly at {pid} (host still offline; 0 false flags created).")
                    break
                error_count += 1
                JOBS.log(f"ERROR on {pid}: {exc} (auto-flagged; continuing to next page)")
                rstate = load_review_state(req.book_id)
                rstate[pid] = {"status": "flagged", "note": f"Auto-error: {exc}"}
                save_review_state(req.book_id, rstate)

            idx += 1
            with JOBS.lock:
                JOBS.state["completed"] = idx

        if not JOBS.stop_event.is_set() and req.mode not in ("layout_only", "refresh_unedited_layouts", "visual_audit"):
            JOBS.log(f"Assembling book.md + rebuilding 768-d semantic index on {req.embed_url}...")
            try:
                stats = rebuild_book_and_index(req.book_id, embed_url=req.embed_url)
                JOBS.log(f"Indexed {stats['nodes_indexed']} nodes & {stats['edges_indexed']} edges ({stats['embedding_models']})")
            except Exception as exc:
                JOBS.log(f"WARNING: Index rebuild skipped ({exc})")

        JOBS.log(f"Job finished (errors={error_count}).")

    started = JOBS.start(worker, mode=req.mode, book_id=req.book_id, total=len(page_list))
    if not started:
        raise HTTPException(status_code=409, detail="Another job is already running. Stop it first.")
    return {"ok": True, "job": JOBS.snapshot()}


@app.post("/api/jobs/stop")
def api_stop_job():
    JOBS.request_stop()
    return {"ok": True, "job": JOBS.snapshot()}


def rebuild_book_and_index(book_id: str, embed_url: str = DEFAULT_EMBED_URL) -> dict[str, Any]:
    dirs = get_book_dirs(book_id)
    dec_files = sorted(
        dirs["decoded"].glob("decoded_p-*.json"),
        key=lambda p: int(re.search(r"p-(\d+)", p.name).group(1)),
    )
    if not dec_files:
        raise HTTPException(status_code=400, detail="No decoded pages found for this book yet.")

    page_docs = [json.loads(f.read_text(encoding="utf-8")) for f in dec_files]
    cursor = BookCursor(book_id=book_id, output_dir=dirs["root"], decoder=DivideAndConquerDecoder(DecoderConfig(dry_run=True)))
    artifacts = cursor.assemble_book(page_docs)

    book_json = json.loads(artifacts["book_json"].read_text(encoding="utf-8"))
    glossary_json = json.loads(artifacts["glossary_json"].read_text(encoding="utf-8"))
    mpath = dirs["root"] / "book_map.json"
    book_map = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else None
    kb = RulesKnowledgeBase(KB_PATH, embedder=get_cached_embedder(embed_url))
    return kb.index_book(book_json, glossary_json, book_map=book_map)


@app.post("/api/books/{book_id}/rebuild")
def api_rebuild(book_id: str, embed_url: str = DEFAULT_EMBED_URL):
    stats = rebuild_book_and_index(book_id, embed_url=embed_url)
    return {"ok": True, "stats": stats}


@app.get("/api/search")
def api_search(
    q: str = Query(..., min_length=1),
    book_id: Optional[str] = None,
    top_k: int = 5,
    mode: str = "fast",
    embed_url: str = DEFAULT_EMBED_URL,
):
    if not KB_PATH.exists():
        return {"results": [], "message": "Knowledge base not built yet."}
    kb = RulesKnowledgeBase(KB_PATH, embedder=get_cached_embedder(embed_url))
    hits = kb.search_rules(q, book_id=book_id or None, top_k=top_k, mode=mode)
    return {"query": q, "mode": mode, "results": hits}


# ======================================================================
# Stage 3: Pageless Manual Compositor, Map-Reduce Summarizer, Library & 2D/3D Graph
# ======================================================================
class ComposeRequest(BaseModel):
    art_mode: str = "active"
    single_file: bool = True
    book_role: Optional[str] = None


class BookMetaRequest(BaseModel):
    book_role: str = "core_rules"
    display_title: Optional[str] = None
    edition: Optional[str] = None
    notes: Optional[str] = None


class SummarizeRequest(BaseModel):
    ollama_url: str = DEFAULT_VLM_URL
    embed_url: str = DEFAULT_EMBED_URL
    model: str = "gemma4:latest"
    force: bool = False
    extractive_only: bool = False
    book_role: Optional[str] = None
    run_async: bool = False


@app.get("/reader", response_class=HTMLResponse)
def serve_reader():
    if not READER_HTML.exists():
        raise HTTPException(status_code=404, detail="reader.html not found")
    return READER_HTML.read_text(encoding="utf-8")


@app.get("/graph", response_class=HTMLResponse)
def serve_graph_2d():
    if not GRAPH_2D_HTML.exists():
        raise HTTPException(status_code=404, detail="graph_2d.html not found")
    return GRAPH_2D_HTML.read_text(encoding="utf-8")


@app.get("/graph3d", response_class=HTMLResponse)
def serve_graph_3d():
    if not GRAPH_3D_HTML.exists():
        raise HTTPException(status_code=404, detail="graph_3d.html not found")
    return GRAPH_3D_HTML.read_text(encoding="utf-8")


@app.get("/chat", response_class=HTMLResponse)
def serve_rules_chat():
    if not CHAT_HTML.exists():
        raise HTTPException(status_code=404, detail="chat.html not found")
    return CHAT_HTML.read_text(encoding="utf-8")


class RulesChatRequest(BaseModel):
    messages: list[dict[str, str]]
    book_ids: Optional[list[str]] = None
    mode: str = "auto"  # auto | direct | map_reduce
    max_pages: int = 5
    plan_text: str = ""
    narrative_text: str = ""
    character_text: str = ""
    history_summary: str = ""
    prior_heat: Optional[dict[str, float]] = None
    model: str = "gemma4:latest"
    ollama_url: str = DEFAULT_VLM_URL
    embed_url: str = DEFAULT_EMBED_URL


@app.get("/api/chat/books")
def api_chat_books():
    """Lists all books currently indexed in the 768-d Rules Knowledge Base."""
    if not KB_PATH.exists():
        return {"books": [], "page_chars": PAGE_CHARS}
    kb = RulesKnowledgeBase(KB_PATH, embedder=get_cached_embedder(DEFAULT_EMBED_URL))
    books: list[dict[str, Any]] = []
    with kb._connect() as conn:
        for r in conn.execute(
            "SELECT book_id, COUNT(*) AS cnt FROM nodes GROUP BY book_id ORDER BY book_id"
        ).fetchall():
            bid = r["book_id"]
            if not bid:
                continue
            meta = load_book_meta(WORKSPACE_DIR / bid, bid)
            books.append({
                "book_id": bid,
                "display_title": meta.get("display_title") or bid.upper(),
                "book_role": meta.get("book_role") or "core_rules",
                "nodes": int(r["cnt"]),
            })
    return {"books": books, "page_chars": PAGE_CHARS}


@app.get("/api/books/{book_id}/page/{pnum}/markdown")
def api_get_page_markdown(book_id: str, pnum: int):
    """Returns canonical rendered Markdown for a single decoded page (used by /chat inline citation drawer)."""
    dirs = get_book_dirs(book_id)
    dpath = dirs["decoded"] / f"decoded_p-{pnum}.json"
    if not dpath.exists():
        raise HTTPException(status_code=404, detail=f"Decoded page p-{pnum} not found for {book_id}")
    pdoc = json.loads(dpath.read_text(encoding="utf-8"))
    printed_p = pdoc.get("printed_page") or pnum
    return {
        "ok": True,
        "book_id": book_id,
        "pdf_page": pnum,
        "printed_page": printed_p,
        "running_headers": pdoc.get("running_headers") or [],
        "is_canonical": bool((pdoc.get("canonical_markdown") or "").strip()),
        "markdown": render_page_markdown(pdoc),
        "studio_url": f"/?book={book_id}&page={pnum}",
        "reader_url": f"/reader?book={book_id}",
    }


@app.get("/tools/latex_renderer.js")
def serve_latex_renderer_js():
    if not LATEX_JS.exists():
        raise HTTPException(status_code=404, detail="latex_renderer.js not found")
    return FileResponse(LATEX_JS, media_type="application/javascript")


@app.get("/tools/dot_renderer.js")
def serve_dot_renderer_js():
    if not DOT_JS.exists():
        raise HTTPException(status_code=404, detail="dot_renderer.js not found")
    return FileResponse(DOT_JS, media_type="application/javascript")


@app.get("/api/pool/status")
def api_pool_status():
    """Returns live ADR-017 Adaptive Model-Sticky LLM Worker Pool status (`lan_9`, `localhost`, `phone_a_friend`)."""
    return {"ok": True, "pool": get_global_llm_pool().status()}


@app.post("/api/chat")
def api_rules_chat(req: RulesChatRequest):
    """Grounded multi-shot Rules & Campaign Chat under the 10-page context budget (5p rules + 4x1p slots + 1p sys/out)."""
    if not KB_PATH.exists():
        raise HTTPException(status_code=400, detail="Rules Knowledge Base not built yet. Run Rebuild Index in Studio first.")
    pool = get_global_llm_pool(lan_url=req.ollama_url, local_url=req.embed_url)
    cli = PoolOllamaAdapter(pool, task_kind="chat_synthesis", priority=PRIORITY_INTERACTIVE)
    if not cli.is_reachable():
        raise HTTPException(status_code=503, detail=f"No LLM workers reachable (LAN={req.ollama_url}, local={req.embed_url})")
    model = cli.resolve_model(req.model, ["gemma4:latest", "gemma3:12b", "qwen2.5-coder:latest"])
    kb = RulesKnowledgeBase(KB_PATH, embedder=get_cached_embedder(req.embed_url))
    try:
        return run_rules_chat_turn(
            messages=req.messages,
            kb=kb,
            workspace_dir=WORKSPACE_DIR,
            llm_client=cli,
            model=model,
            book_ids=req.book_ids,
            mode=req.mode,
            max_pages=req.max_pages,
            plan_text=req.plan_text,
            narrative_text=req.narrative_text,
            character_text=req.character_text,
            history_summary=req.history_summary,
            prior_heat=req.prior_heat,
            llm_busy=bool(JOBS.snapshot().get("running")),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.put("/api/books/{book_id}/meta")
def api_update_book_meta(book_id: str, req: BookMetaRequest):
    if req.book_role not in BOOK_ROLES:
        raise HTTPException(status_code=400, detail=f"Invalid book_role; expected one of {BOOK_ROLES}")
    dirs = get_book_dirs(book_id)
    meta = load_book_meta(dirs["root"], book_id)
    meta["book_role"] = req.book_role
    if req.display_title is not None:
        meta["display_title"] = req.display_title.strip() or meta["display_title"]
    if req.edition is not None:
        meta["edition"] = req.edition.strip() or meta["edition"]
    if req.notes is not None:
        meta["notes"] = req.notes
    save_book_meta(dirs["root"], meta)
    build_library_catalog(WORKSPACE_DIR, KNOWLEDGE_DIR)
    return {"ok": True, "meta": meta}


@app.post("/api/books/{book_id}/compose")
def api_compose_book(book_id: str, req: Optional[ComposeRequest] = None):
    req = req or ComposeRequest()
    dirs = get_book_dirs(book_id)
    rstate = load_review_state(book_id)
    total_pages = None
    try:
        pdf_path = get_book_pdf(book_id)
        if pdf_path and pdf_path.exists():
            doc = pdfium.PdfDocument(str(pdf_path))
            total_pages = len(doc)
            doc.close()
    except Exception:
        total_pages = None
    try:
        manifest = compose_book_package(
            book_id=book_id,
            book_root=dirs["root"],
            art_mode=req.art_mode,
            single_file=req.single_file,
            book_role_override=req.book_role,
            review_state=rstate,
            total_book_pages=total_pages,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    catalog = build_library_catalog(WORKSPACE_DIR, KNOWLEDGE_DIR)
    JOBS.log(
        f"Composed pageless manual for {book_id}: {manifest['stats']['chapters']} chapters, "
        f"{manifest['stats']['tables']} tables, {manifest['stats']['citations']} citations."
    )
    return {"ok": True, "manifest": manifest, "library_books": catalog["total_books"]}


def _run_summarize_and_index(book_id: str, req: SummarizeRequest) -> dict[str, Any]:
    dirs = get_book_dirs(book_id)
    res = summarize_book_package(
        book_id=book_id,
        book_root=dirs["root"],
        ollama_url=req.ollama_url,
        model=req.model,
        force=req.force,
        extractive_only=req.extractive_only,
        book_role_override=req.book_role,
        log_cb=JOBS.log,
        stop_check=JOBS.stop_event.is_set,
    )

    # Index Level 1/2/3 summaries as 768-d vectors + SUMMARIZES edges if embedder reachable
    index_stats: Optional[dict[str, Any]] = None
    try:
        embedder = get_cached_embedder(req.embed_url)
        kb = RulesKnowledgeBase(KB_PATH, embedder=embedder)
        leaves = kb.get_leaf_nodes(book_id)
        s_nodes, s_edges = build_summary_graph_nodes_and_edges(book_id, res, existing_leaf_nodes=leaves)
        index_stats = kb.upsert_summary_nodes(book_id, s_nodes, s_edges)
        JOBS.log(
            f"Indexed Map-Reduce pyramid for {book_id}: {index_stats['summary_nodes_indexed']} summary nodes, "
            f"{index_stats['summary_edges_indexed']} SUMMARIZES edges."
        )
    except Exception as exc:
        JOBS.log(f"Summary vector upsert skipped ({exc})")

    build_library_catalog(WORKSPACE_DIR, KNOWLEDGE_DIR)
    return {
        "book_id": book_id,
        "book_role": res["book_role"],
        "mode": res["mode"],
        "sections_total": res["sections_total"],
        "sections_computed": res["sections_computed"],
        "sections_cached": res["sections_cached"],
        "chapters_total": res["chapters_total"],
        "chapters_computed": res["chapters_computed"],
        "chapters_cached": res["chapters_cached"],
        "book_brief": res["book_brief"],
        "index_stats": index_stats,
    }


@app.post("/api/books/{book_id}/summarize")
def api_summarize_book(book_id: str, req: Optional[SummarizeRequest] = None):
    req = req or SummarizeRequest()
    if req.run_async:
        def worker():
            JOBS.log(f"Starting Map-Reduce summarization for {book_id} (role={req.book_role or 'auto'}, extractive_only={req.extractive_only})...")
            _run_summarize_and_index(book_id, req)
            JOBS.log(f"Map-Reduce summarization finished for {book_id}.")

        started = JOBS.start(worker, mode="summarize", book_id=book_id, total=1)
        if not started:
            raise HTTPException(status_code=409, detail="Another background job is already running.")
        return {"ok": True, "async": True, "job": JOBS.snapshot()}

    try:
        summary = _run_summarize_and_index(book_id, req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "async": False, "summary": summary}


@app.get("/api/books/{book_id}/package")
def api_get_book_package(book_id: str):
    dirs = get_book_dirs(book_id)
    pkg_dir = dirs["root"] / "package"
    manifest_path = pkg_dir / "manifest.json"
    brief_path = pkg_dir / "summaries" / "book_brief.json"
    reg_path = pkg_dir / "citation_registry.json"
    ch_sum_dir = pkg_dir / "summaries" / "chapters"

    meta = load_book_meta(dirs["root"], book_id)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    brief = json.loads(brief_path.read_text(encoding="utf-8")) if brief_path.exists() else None
    ch_dossiers = []
    if ch_sum_dir.exists():
        for p in sorted(ch_sum_dir.glob("*.json")):
            try:
                ch_dossiers.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                pass
    citations_count = 0
    if reg_path.exists():
        try:
            citations_count = len(json.loads(reg_path.read_text(encoding="utf-8")).get("by_uri") or {})
        except Exception:
            pass
    return {
        "book_id": book_id,
        "meta": meta,
        "book_roles": list(BOOK_ROLES),
        "packaged": manifest is not None,
        "manifest": manifest,
        "book_brief": brief,
        "chapter_dossiers": ch_dossiers,
        "citations_count": citations_count,
    }


@app.get("/api/books/{book_id}/manual/{rel_path:path}")
def api_serve_manual_file(book_id: str, rel_path: str):
    dirs = get_book_dirs(book_id)
    manual_root = (dirs["root"] / "package" / "manual").resolve()
    target = (manual_root / rel_path).resolve()
    if not str(target).startswith(str(manual_root)) or not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Manual file not found: {rel_path}")
    ext = target.suffix.lower()
    if ext == ".md":
        return Response(content=target.read_text(encoding="utf-8"), media_type="text/markdown; charset=utf-8")
    if ext == ".svg":
        return Response(content=target.read_text(encoding="utf-8"), media_type="image/svg+xml")
    return FileResponse(target)


@app.get("/api/library")
def api_get_library():
    catalog = build_library_catalog(WORKSPACE_DIR, KNOWLEDGE_DIR)
    return catalog


@app.get("/api/resolve")
def api_resolve_uri(uri: str = Query(..., min_length=5)):
    """Resolves a canonical `gygaix://<book_id>/...` URI into manual link, citation, and pushable media payload."""
    m = re.match(r"^gygaix://([^/]+)(?:/(.*))?$", uri.strip())
    if not m:
        raise HTTPException(status_code=400, detail="URI must start with gygaix://<book_id>")
    book_id = m.group(1)
    dirs = get_book_dirs(book_id)
    reg_path = dirs["root"] / "package" / "citation_registry.json"
    if not reg_path.exists():
        raise HTTPException(status_code=404, detail=f"Book '{book_id}' is not composed yet.")
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    entry = (reg.get("by_uri") or {}).get(uri.strip())
    if not entry:
        # Handle root book URI
        if uri.strip() == f"gygaix://{book_id}":
            return {
                "ok": True,
                "uri": uri.strip(),
                "type": "book",
                "book_id": book_id,
                "manual_url": f"/reader?book={book_id}&file=README.md",
            }
        raise HTTPException(status_code=404, detail=f"URI not found in {book_id}: {uri}")
    mpath = entry.get("manual_path") or "README.md"
    fpart, _, anchor = mpath.partition("#")
    return {
        "ok": True,
        **entry,
        "reader_url": f"/reader?book={book_id}&file={fpart}" + (f"#{anchor}" if anchor else ""),
        "raw_manual_url": f"/api/books/{book_id}/manual/{fpart}",
    }


@app.get("/api/graph/subgraph")
def api_graph_subgraph(
    book_id: Optional[str] = None,
    node_types: Optional[str] = None,
    edge_types: Optional[str] = None,
    q: Optional[str] = None,
    center_id: Optional[str] = None,
    depth: int = 2,
    limit: int = 260,
    include_hubs: bool = True,
    include_3d: bool = True,
    embed_url: str = DEFAULT_EMBED_URL,
):
    if not KB_PATH.exists():
        return {"nodes": [], "links": [], "meta": {"total_db_nodes": 0, "books": [], "node_types": [], "edge_types": []}}
    kb = RulesKnowledgeBase(KB_PATH, embedder=get_cached_embedder(embed_url))
    nt_list = [x.strip() for x in node_types.split(",") if x.strip()] if node_types else None
    et_list = [x.strip() for x in edge_types.split(",") if x.strip()] if edge_types else None
    return kb.get_graph_subgraph(
        book_id=book_id or None,
        node_types=nt_list,
        edge_types=et_list,
        query=q or None,
        center_id=center_id or None,
        depth=max(1, min(3, depth)),
        limit=max(20, min(1200, limit)),
        include_taxonomy_hubs=include_hubs,
        include_3d_pca=include_3d,
    )


@app.get("/api/graph/node/{node_id:path}")
def api_graph_node_detail(node_id: str, embed_url: str = DEFAULT_EMBED_URL):
    if not KB_PATH.exists():
        raise HTTPException(status_code=404, detail="Knowledge base not built yet.")
    kb = RulesKnowledgeBase(KB_PATH, embedder=get_cached_embedder(embed_url))
    detail = kb.get_node_detail(node_id)
    if not detail:
        # Handle virtual taxonomy hub clicks cleanly
        if node_id.startswith(("category:", "theme:", "cross_book:")):
            kind, label = node_id.split(":", 1)
            return {
                "id": node_id,
                "book_id": "corpus",
                "node_type": kind,
                "title": label.replace("_", " ").title(),
                "content_markdown": f"Concept hub grouping all rules, tables, and summaries tagged **`{label}`** across the corpus.",
                "pages": [],
                "categories": [label] if kind == "category" else [],
                "themes": [label] if kind == "theme" else [],
                "neighbors": [],
            }
        raise HTTPException(status_code=404, detail=f"Node not found: {node_id}")

    # Enrich with manual reader URL if packaged
    bid = detail["book_id"]
    cit = detail.get("citation") or {}
    if cit.get("manual_path"):
        fp, _, anc = cit["manual_path"].partition("#")
        detail["reader_url"] = f"/reader?book={bid}&file={fp}" + (f"#{anc}" if anc else "")
    elif detail.get("pages"):
        reg_path = WORKSPACE_DIR / bid / "package" / "citation_registry.json"
        if reg_path.exists():
            try:
                reg = json.loads(reg_path.read_text(encoding="utf-8"))
                mp = (reg.get("by_printed_page") or {}).get(str(detail["pages"][0]))
                if mp:
                    fp, _, anc = mp.partition("#")
                    detail["reader_url"] = f"/reader?book={bid}&file={fp}" + (f"#{anc}" if anc else "")
            except Exception:
                pass
    if cit.get("pdf_pages"):
        detail["studio_url"] = f"/?book={bid}&page={cit['pdf_pages'][0]}"
    elif cit.get("pdf_page"):
        detail["studio_url"] = f"/?book={bid}&page={cit['pdf_page']}"
    return detail


# ======================================================================
# P0 + P3 + P4: Autonomous QA Gatekeeper, Self-Healer, Batch Rationalizer & Book Watchdog
# ======================================================================
class QASweepRequest(BaseModel):
    pages: Optional[str] = None
    allow_vlm: bool = False
    run_rationalizer: bool = False
    clear_infra_flags: bool = True
    check_uncovered_ink: bool = False
    ollama_url: str = DEFAULT_VLM_URL
    model: str = "gemma4:latest"
    run_async: bool = False


@app.post("/api/books/{book_id}/clear-infra-flags")
def api_clear_infra_flags(book_id: str):
    """Clears false `flagged` statuses created by LAN Ollama outages/timeouts."""
    rstate = load_review_state(book_id)
    cleaned, cleared_pids = clear_infra_false_flags(rstate)
    if cleared_pids:
        save_review_state(book_id, cleaned)
        JOBS.log(f"Cleared {len(cleared_pids)} false infra-outage flag(s) on {book_id}: {cleared_pids[:8]}")
    return {"ok": True, "book_id": book_id, "cleared_count": len(cleared_pids), "cleared_pages": cleared_pids}


@app.get("/api/books/{book_id}/watchdog")
def api_book_watchdog(book_id: str):
    """Agent 4: Cross-Page Continuity & Book Health Scorecard (~50ms, zero LLM)."""
    dirs = get_book_dirs(book_id)
    rstate = load_review_state(book_id)
    return audit_book_continuity(book_id, dirs["root"], review_state=rstate)


def _execute_qa_sweep(book_id: str, req: QASweepRequest) -> dict[str, Any]:
    dirs = get_book_dirs(book_id)
    rstate = load_review_state(book_id)
    cleared_infra: list[str] = []
    if req.clear_infra_flags:
        rstate, cleared_infra = clear_infra_false_flags(rstate)

    mpath = dirs["root"] / "book_map.json"
    book_map = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else None
    dec_files = sorted(
        dirs["decoded"].glob("decoded_p-*.json"),
        key=lambda p: int(re.search(r"p-(\d+)", p.name).group(1)),
    ) if dirs["decoded"].exists() else []
    avail_pages = [int(re.search(r"p-(\d+)", f.name).group(1)) for f in dec_files]
    if req.pages:
        req_set = set(parse_page_spec(req.pages, max_page=max(avail_pages or [1])) or [])
        target_pages = [p for p in avail_pages if p in req_set]
    else:
        target_pages = avail_pages

    decoder = None
    if req.allow_vlm:
        cand = DivideAndConquerDecoder(DecoderConfig(ollama_url=req.ollama_url, enable_thinking=False))
        if cand.online:
            decoder = cand

    rat_client = None
    if req.run_rationalizer:
        c = OllamaClient(req.ollama_url, timeout_s=180)
        if c.is_reachable():
            rat_client = c

    healed_pages: list[dict[str, Any]] = []
    auto_verified_count = 0
    flagged_count = 0
    protected_count = 0
    rationalized_count = 0
    total_actions = 0
    active_ifttt_rules = load_ifttt_rules(IFTTT_RULES_PATH)

    for idx, pnum in enumerate(target_pages):
        if JOBS.stop_event.is_set() and req.run_async:
            break
        pid = f"p-{pnum}"
        cur_entry = rstate.get(pid)
        res = heal_page_autonomous(
            book_id=book_id,
            book_root=dirs["root"],
            pnum=pnum,
            review_entry=cur_entry,
            book_map=book_map,
            decoder=decoder,
            allow_vlm=req.allow_vlm,
            check_uncovered_ink=req.check_uncovered_ink,
            ifttt_rules=active_ifttt_rules,
        )
        if res.get("reason") == "human_protected":
            protected_count += 1
            continue

        actions = res.get("actions_taken") or []
        if actions:
            total_actions += len(actions)
            healed_pages.append({"page_id": pid, "actions": actions, "status": res["recommended_status"]})

        rec_st = res.get("recommended_status")
        if rec_st == "auto_verified":
            auto_verified_count += 1
            rstate[pid] = {
                "status": "auto_verified",
                "note": (f"Auto-healed ({'; '.join(actions)})" if actions else "Passed Agent 1 Deterministic Gatekeeper"),
            }
        elif rec_st == "flagged":
            # Optional Agent 3 Semantic Rationalizer escalation on unresolved pages
            issues_after = (res.get("audit_after") or {}).get("issues") or []
            note_summary = "; ".join(i.get("detail") or i.get("code") for i in issues_after[:3])
            if rat_client is not None:
                try:
                    dpath = dirs["decoded"] / f"decoded_{pid}.json"
                    layout = ensure_page_layout(book_id, pnum, force=False)
                    pdoc = json.loads(dpath.read_text(encoding="utf-8"))
                    work_img = None
                    try:
                        img_path = dirs["images"] / f"{pid}.jpg"
                        if img_path.exists():
                            work_img = Image.open(img_path).convert("RGB")
                    except Exception:
                        work_img = None
                    rat = rationalize_page(
                        layout,
                        pdoc,
                        work_img,
                        rat_client,
                        model=req.model,
                        ifttt_rules=active_ifttt_rules,
                        book_id=book_id,
                    )
                    pdoc["rationalization"] = rat
                    _atomic_write_json(dpath, pdoc)
                    rationalized_count += 1
                    if rat.get("verdict"):
                        note_summary = f"Rationalizer: {rat['verdict']}"
                except Exception as exc:
                    JOBS.log(f"Agent 3 Rationalizer skipped on {pid}: {exc}")
            flagged_count += 1
            rstate[pid] = {"status": "flagged", "note": f"QA Gatekeeper: {note_summary}"}

        if req.run_async:
            with JOBS.lock:
                JOBS.state["completed"] = idx + 1
                JOBS.state["current_page"] = pnum

    save_review_state(book_id, rstate)
    watchdog = audit_book_continuity(book_id, dirs["root"], review_state=rstate)
    JOBS.log(
        f"QA Sweep on {book_id}: {len(target_pages)} pages checked | "
        f"auto_verified={auto_verified_count}, healed={len(healed_pages)} ({total_actions} fixes), "
        f"flagged={flagged_count}, protected={protected_count}, cleared_infra={len(cleared_infra)}."
    )
    return {
        "ok": True,
        "book_id": book_id,
        "pages_checked": len(target_pages),
        "cleared_infra_flags": len(cleared_infra),
        "auto_verified": auto_verified_count,
        "healed_pages_count": len(healed_pages),
        "total_fixes_applied": total_actions,
        "healed_pages": healed_pages[:40],
        "flagged": flagged_count,
        "human_protected": protected_count,
        "rationalized": rationalized_count,
        "watchdog": watchdog,
    }


@app.post("/api/books/{book_id}/qa-sweep")
def api_qa_sweep(book_id: str, req: Optional[QASweepRequest] = None):
    req = req or QASweepRequest()
    if req.run_async:
        dirs = get_book_dirs(book_id)
        total = len(list(dirs["decoded"].glob("decoded_p-*.json"))) if dirs["decoded"].exists() else 1

        def worker():
            JOBS.log(f"Starting Autonomous QA Sweep on {book_id} (allow_vlm={req.allow_vlm}, rationalizer={req.run_rationalizer})...")
            _execute_qa_sweep(book_id, req)

        started = JOBS.start(worker, mode="qa_sweep", book_id=book_id, total=max(1, total))
        if not started:
            raise HTTPException(status_code=409, detail="Another background job is already running.")
        return {"ok": True, "async": True, "job": JOBS.snapshot()}
    return _execute_qa_sweep(book_id, req)


# ======================================================================
# Human-in-the-Loop IFTTT Learned Validation Rules API
# ======================================================================
@app.get("/api/ifttt/rules")
def api_list_ifttt_rules(book_id: Optional[str] = None, min_support: int = 2):
    """Returns active IFTTT rules, plus auto-mined suggestions & verified-page backtests for `book_id`."""
    rules = load_ifttt_rules(IFTTT_RULES_PATH)
    suggestions: list[dict[str, Any]] = []
    corrections_count = 0
    recent_corrections: list[dict[str, Any]] = []

    if book_id:
        dirs = get_book_dirs(book_id)
        rstate = load_review_state(book_id)
        events = load_corrections(dirs["root"])
        corrections_count = len(events)
        recent_corrections = events[-10:][::-1]

        # Attach live verified-page backtest stats to each saved rule
        enriched_rules: list[dict[str, Any]] = []
        for r in rules:
            rcopy = dict(r)
            scope = rcopy.get("scope") or "global"
            if scope in ("global", book_id):
                rcopy["backtest"] = backtest_rule(rcopy, dirs["root"], book_id, review_state=rstate)
            enriched_rules.append(rcopy)
        rules = enriched_rules

        # Mine recurring manual-edit patterns and backtest each candidate
        mined = mine_candidate_rules(
            dirs["root"],
            book_id,
            min_support=max(1, int(min_support)),
            existing_rules=rules,
        )
        for cand in mined:
            cand["backtest"] = backtest_rule(cand, dirs["root"], book_id, review_state=rstate)
            suggestions.append(cand)

    return {
        "ok": True,
        "book_id": book_id,
        "rules": rules,
        "suggestions": suggestions,
        "corrections_count": corrections_count,
        "recent_corrections": recent_corrections,
    }


@app.post("/api/ifttt/rules")
def api_upsert_ifttt_rule(payload: dict[str, Any]):
    """Creates or updates an IFTTT rule in `knowledge/ifttt_rules.json` and optionally backtests it."""
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Rule payload must be a JSON object.")
    book_id = payload.get("book_id")
    rule_in = payload.get("rule") if isinstance(payload.get("rule"), dict) else payload
    if not isinstance(rule_in.get("if"), dict) or not rule_in.get("if"):
        raise HTTPException(status_code=400, detail="Rule must include a non-empty `if` conditions dict.")
    if not isinstance(rule_in.get("then"), dict) or not rule_in["then"].get("op"):
        raise HTTPException(status_code=400, detail="Rule must include a `then` action with `op`.")
    try:
        saved = upsert_ifttt_rule(IFTTT_RULES_PATH, rule_in)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    bt = None
    target_book = book_id or (saved["scope"] if saved["scope"] != "global" else None)
    if target_book:
        dirs = get_book_dirs(target_book)
        if dirs["root"].exists():
            bt = backtest_rule(saved, dirs["root"], target_book, review_state=load_review_state(target_book))
    JOBS.log(f"Saved IFTTT rule '{saved['name']}' (id={saved['id']}, scope={saved['scope']}, mode={saved['mode']}).")
    return {"ok": True, "rule": saved, "backtest": bt}


@app.delete("/api/ifttt/rules/{rule_id}")
def api_delete_ifttt_rule(rule_id: str):
    """Deletes a saved IFTTT rule by ID."""
    removed = delete_ifttt_rule(IFTTT_RULES_PATH, rule_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"IFTTT rule '{rule_id}' not found.")
    JOBS.log(f"Deleted IFTTT rule '{rule_id}'.")
    return {"ok": True, "deleted": rule_id}


@app.post("/api/ifttt/backtest")
def api_backtest_ifttt_rule(payload: dict[str, Any]):
    """Dry-runs any candidate or active IFTTT rule against all decoded pages of `book_id`."""
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Payload must be a JSON object.")
    book_id = payload.get("book_id")
    rule = payload.get("rule") if isinstance(payload.get("rule"), dict) else payload
    if not book_id:
        raise HTTPException(status_code=400, detail="`book_id` is required for backtesting.")
    if not isinstance(rule.get("if"), dict) or not rule.get("if"):
        raise HTTPException(status_code=400, detail="Rule must include a non-empty `if` dict.")
    if not isinstance(rule.get("then"), dict) or not rule["then"].get("op"):
        raise HTTPException(status_code=400, detail="Rule must include a `then` dict with `op`.")
    dirs = get_book_dirs(book_id)
    rstate = load_review_state(book_id)
    bt = backtest_rule(rule, dirs["root"], book_id, review_state=rstate)
    return {"ok": True, "book_id": book_id, "backtest": bt}


if __name__ == "__main__":
    AMBIENT.start()
    print("============================================================")
    print("  D&D Book Ingestion Studio -> http://localhost:8765")
    print("  Manual Reader             -> http://localhost:8765/reader")
    print("  2D Semantic Graph         -> http://localhost:8765/graph")
    print("  3D Semantic Graph         -> http://localhost:8765/graph3d")
    print("  Ambient CPU Layout Worker: ENABLED (yields when busy)")
    print("============================================================")
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
