"""
D&D Book Ingestion Studio — Local FastAPI Server & Background Worker.

Launch:
    py server.py
    # Then open http://localhost:8765 in Chrome/Edge
"""

from __future__ import annotations

import io
import json
import re
import sys
import threading
import time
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

from src.book_cursor import BookCursor, DecoderConfig, DivideAndConquerDecoder, OllamaClient, polish_page_markdown
from src.layout_engine import HybridLayoutEngine, LayoutConfig
from src.pdf_loader import extract_pdf_pages, parse_page_spec
from src.prereader import BookPreReader
from src.semantic_index import DEFAULT_EMBED_URL, Embedder768, RulesKnowledgeBase

BOOKS_DIR = ROOT / "books"
WORKSPACE_DIR = ROOT / "workspace"
STUDIO_HTML = ROOT / "tools" / "studio.html"
KB_PATH = ROOT / "knowledge" / "dnd_rules.db"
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
            try:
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
_PDF_PAGE_COUNT_CACHE: dict[str, int] = {}
_EMBEDDER_CACHE: dict[str, Embedder768] = {}
_PAGE_LOCKS: dict[tuple[str, int], threading.Lock] = {}
_PAGE_LOCKS_GUARD = threading.Lock()
_VLM_DECODE_LOCK = threading.Lock()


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
        "review": out / "review_state.json",
    }
    for k in ("root", "pages", "layouts", "decoded", "assets"):
        d[k].mkdir(parents=True, exist_ok=True)
    return d


def load_review_state(book_id: str) -> dict[str, Any]:
    rpath = get_book_dirs(book_id)["review"]
    if rpath.exists():
        return json.loads(rpath.read_text(encoding="utf-8"))
    return {}


def save_review_state(book_id: str, data: dict[str, Any]) -> None:
    rpath = get_book_dirs(book_id)["review"]
    rpath.write_text(json.dumps(data, indent=2), encoding="utf-8")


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
    lpath.write_text(json.dumps(layout, indent=2), encoding="utf-8")
    return layout


def render_page_markdown(page_doc: Optional[dict[str, Any]], use_polished: bool = True) -> str:
    if not page_doc:
        return ""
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
    ollama_url: str = DEFAULT_OLLAMA_URL
    force: bool = True


class ContentSaveRequest(BaseModel):
    blocks: list[dict[str, Any]]
    printed_page: Optional[int] = None
    running_headers: Optional[list[str]] = None
    review_status: Optional[str] = None
    review_note: Optional[str] = None


class JobStartRequest(BaseModel):
    book_id: str
    mode: str = "decode_range"  # layout_only | decode_range | autorun
    pages: Optional[str] = None
    chapter: Optional[str] = None
    start_page: int = 1
    end_page: Optional[int] = None
    force: bool = False
    auto_polish: bool = False
    ollama_url: str = DEFAULT_VLM_URL
    embed_url: str = DEFAULT_EMBED_URL


class PolishRequest(BaseModel):
    ollama_url: str = DEFAULT_VLM_URL
    model: str = "gemma4:latest"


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
    }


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
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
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


@app.post("/api/books/{book_id}/page/{pnum}/layout")
def api_rerun_layout(book_id: str, pnum: int, req: LayoutRunRequest):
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
    with get_page_lock(book_id, pnum):
        return _save_layout_locked(book_id, pnum, req)


def _save_layout_locked(book_id: str, pnum: int, req: LayoutSaveRequest):
    dirs = get_book_dirs(book_id)
    pid = f"p-{pnum}"
    lpath = dirs["layouts"] / f"layout_{pid}.json"
    layout = ensure_page_layout(book_id, pnum, force=False)

    meta = layout["page_metadata"]
    sx_hi = meta["highres_width"] / float(max(1, meta["source_width"]))
    sy_hi = meta["highres_height"] / float(max(1, meta["source_height"]))
    sx_wk = meta["work_width"] / float(max(1, meta["source_width"]))
    sy_wk = meta["work_height"] / float(max(1, meta["source_height"]))

    cleaned_blocks = []
    for idx, b in enumerate(req.blocks):
        bbox = [int(round(v)) for v in b["bbox"]]
        role = b.get("role", "paragraph")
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
                "id": b.get("id") or f"block_custom_{idx + 1}",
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

    # Re-normalize sequential 1..K reading order for active body blocks
    body_blks = [b for b in cleaned_blocks if b["role"] not in ("running_header", "page_number", "noise")]
    body_blks.sort(key=lambda b: (b["reading_order"] if b["reading_order"] is not None else 9999))
    for i, b in enumerate(body_blks, start=1):
        b["reading_order"] = i

    layout["blocks"] = cleaned_blocks
    layout["page_metadata"]["total_blocks"] = len(cleaned_blocks)
    layout["page_metadata"]["total_reading_blocks"] = len(body_blks)
    layout["page_metadata"]["human_edited_layout"] = True
    lpath.write_text(json.dumps(layout, indent=2), encoding="utf-8")

    # Keep decoded JSON roles/order/printed_page synchronized if already decoded
    dpath = dirs["decoded"] / f"decoded_{pid}.json"
    decoded = None
    if dpath.exists():
        decoded = json.loads(dpath.read_text(encoding="utf-8"))
        if req.printed_page is not None:
            decoded["printed_page"] = req.printed_page
        old_by_id = {b["id"].split(":")[-1]: b for b in decoded.get("blocks", [])}
        new_dec_blocks = []
        for lb in body_blks:
            prev = old_by_id.get(lb["id"], {})
            new_dec_blocks.append(
                {
                    **prev,
                    "id": f"{pid}:{lb['id']}",
                    "role": lb["role"],
                    "reading_order": lb["reading_order"],
                    "bbox": lb["bbox"],
                    "highres_bbox": lb["meta"]["highres_bbox"],
                    "orientation_deg": lb["orientation_deg"],
                    "content": prev.get("content", ""),
                }
            )
        decoded["blocks"] = new_dec_blocks
        decoded["layout_dirty"] = True
        dpath.write_text(json.dumps(decoded, indent=2, ensure_ascii=False), encoding="utf-8")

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


@app.post("/api/books/{book_id}/page/{pnum}/decode")
def api_decode_page_or_block(book_id: str, pnum: int, req: DecodeRequest):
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
                dec = decoder.decode_block(hi_img, target_blk, hints, dirs["assets"], pid)

        # Re-read the FRESHEST decoded_p-*.json under page lock and merge ONLY this block!
        full_id = f"{pid}:{short_id}"
        eff_role = dec.get("visual_type") if (target_blk["role"] == "illustration" and dec.get("visual_type") in ("diagram", "map")) else target_blk["role"]
        with get_page_lock(book_id, pnum):
            page_doc = json.loads(dpath.read_text(encoding="utf-8"))
            replaced = False
            for i, b in enumerate(page_doc.get("blocks", [])):
                if b["id"] == full_id or b["id"].endswith(f":{short_id}"):
                    page_doc["blocks"][i] = {
                        **b,
                        **dec,
                        "role": eff_role,
                        "bbox": target_blk["bbox"],
                        "highres_bbox": target_blk["meta"]["highres_bbox"],
                        "orientation_deg": target_blk.get("orientation_deg", 0),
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
                        **dec,
                    }
                )
                page_doc["blocks"].sort(key=lambda b: b.get("reading_order") or 9999)

            page_doc["layout_dirty"] = False
            dpath.write_text(json.dumps(page_doc, indent=2, ensure_ascii=False), encoding="utf-8")
        JOBS.log(f"Re-decoded {pid}:{short_id} cleanly ({len(dec.get('content', ''))} chars).")
        return {"ok": True, "decoded": page_doc, "markdown": render_page_markdown(page_doc)}

    # Full single-page decode (serialized on VLM + locked write)
    JOBS.log(f"Decoding full {pid} ({layout['page_metadata']['total_reading_blocks']} blocks)...")
    with _VLM_DECODE_LOCK:
        page_doc = cursor.read_page(pnum, layout, force=req.force)
    with get_page_lock(book_id, pnum):
        page_doc["layout_dirty"] = False
        (dirs["decoded"] / f"decoded_{pid}.json").write_text(json.dumps(page_doc, indent=2, ensure_ascii=False), encoding="utf-8")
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
    for blk in page_doc.get("blocks", []):
        if blk["id"] in edits_by_id:
            ed = edits_by_id[blk["id"]]
            if "content" in ed:
                blk["content"] = ed["content"]
            if "role" in ed:
                blk["role"] = ed["role"]
            blk["human_edited"] = True

    page_doc["human_edited"] = True
    # Clear stale polished overlay when user edits underlying block text directly
    page_doc.pop("polished_markdown", None)
    page_doc.pop("polish_stats", None)
    dpath.write_text(json.dumps(page_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    if req.review_status is not None or req.review_note is not None:
        rstate = load_review_state(book_id)
        cur = rstate.get(pid, {})
        if req.review_status is not None:
            cur["status"] = req.review_status
        if req.review_note is not None:
            cur["note"] = req.review_note
        rstate[pid] = cur
        save_review_state(book_id, rstate)

    return {"ok": True, "decoded": page_doc, "markdown": render_page_markdown(page_doc)}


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
        dpath.write_text(json.dumps(page_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"ok": True, "decoded": page_doc, "markdown": render_page_markdown(page_doc, use_polished=False)}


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
        if req.mode != "layout_only":
            decoder = DivideAndConquerDecoder(DecoderConfig(ollama_url=req.ollama_url, enable_thinking=False))
            if not decoder.online:
                raise RuntimeError(f"Ollama VLM server not reachable at {req.ollama_url}")
            cursor = BookCursor(book_id=req.book_id, output_dir=dirs["root"], decoder=decoder)
            JOBS.log(f"Connected VLM {req.ollama_url} ({decoder.ocr_model} / {decoder.vision_model}, think=False)")

        error_count = 0
        for idx, pnum in enumerate(page_list):
            if JOBS.stop_event.is_set():
                JOBS.log(f"Paused cleanly before p-{pnum}.")
                break
            with JOBS.lock:
                JOBS.state["current_page"] = pnum

            pid = f"p-{pnum}"
            try:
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
                    if needs_redecode:
                        JOBS.log(f"Decoding {pid} ({pm['total_reading_blocks']} blocks, rot={pm['body_rotation_deg']}°)...")
                        pdoc = cursor.read_page(pnum, layout, force=True)
                        pdoc["layout_dirty"] = False
                        if req.auto_polish:
                            raw_md = render_page_markdown(pdoc, use_polished=False)
                            pres = polish_page_markdown(raw_md, pdoc, decoder.client, model=decoder.vision_model)
                            if pres.get("ok"):
                                pdoc["polished_markdown"] = pres["markdown"]
                                pdoc["polish_stats"] = pres["stats"]
                                JOBS.log(f"Auto-polished {pid} (fidelity={pres['stats']['numeric_fidelity']*100:.1f}%)")
                        dpath.write_text(json.dumps(pdoc, indent=2, ensure_ascii=False), encoding="utf-8")
                        JOBS.log(f"Done {pid} -> printed p.{pdoc.get('printed_page')} | glossary={len(cursor.state.live_glossary)} terms")
            except Exception as exc:
                error_count += 1
                JOBS.log(f"ERROR on {pid}: {exc} (auto-flagged; continuing to next page)")
                rstate = load_review_state(req.book_id)
                rstate[pid] = {"status": "flagged", "note": f"Auto-error: {exc}"}
                save_review_state(req.book_id, rstate)

            with JOBS.lock:
                JOBS.state["completed"] = idx + 1

        if not JOBS.stop_event.is_set() and req.mode != "layout_only":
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
    embed_url: str = DEFAULT_EMBED_URL,
):
    if not KB_PATH.exists():
        return {"results": [], "message": "Knowledge base not built yet."}
    kb = RulesKnowledgeBase(KB_PATH, embedder=get_cached_embedder(embed_url))
    hits = kb.search_rules(q, book_id=book_id or None, top_k=top_k)
    return {"query": q, "results": hits}


if __name__ == "__main__":
    print("============================================================")
    print("  D&D Book Ingestion Studio -> http://localhost:8765")
    print("============================================================")
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
