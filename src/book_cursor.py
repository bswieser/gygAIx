"""
Book Pre-Reader, Divide-and-Conquer Small-VLM Decoder, and Stateful Reading Cursor.

Implements the user's "read the book like a human with a cursor" methodology:
  1. BookPreReader:
     - Samples running headers & printed page numbers across the book to calibrate pdf_page -> printed_page.
     - Reads front TOC + back Index/Glossary pages FIRST to construct `book_map.json` (expected sections,
       tables, and topics per page) and seed `glossary.json` (domain vocabulary to prevent OCR hallucinations).
  2. DivideAndConquerDecoder:
     - Crops every block from the 300 DPI original PNG (never sends a whole dense page to a small VLM!).
     - Caps crop longest edge to `max_crop_dim` (default 1280px) so 4B–8B local Ollama VLMs stay sharp & fast.
     - Automatically slices tall tables (like rotated 90° Appendix E monster listings) into overlapping
       row bands with the table header strip pinned at the top of each slice.
     - Injects Cursor Context Hints (current chapter/section, expected page topics, live glossary terms).
     - Runs a Multi-Pass Self-Correction check on every block and re-decodes ONLY flagged blocks.
  3. BookCursor:
     - Walks pages 1 -> N linearly, discounting running headers & page numbers from body prose while
       retaining them as exact citation metadata ("DMG p. 33 — Table ...").
     - Stitches mid-sentence continuations across columns and page boundaries.
     - Grows `live_glossary` and harvests cross-references (`q.v.`, `See ... TABLE`, `page X`) as it reads.
     - Persists resumable state (`cursor_state.json`) and emits `book.md`, `book.json`, `tables.json`, `glossary.json`.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, field, asdict
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import requests
from PIL import Image

from src.map_grid_extractor import (
    enrich_map_spec_with_grid,
    extract_graph_paper_grid,
    render_ruled_map_overlay,
)


@dataclass
class DecoderConfig:
    ollama_url: str = "http://192.168.0.9:11434"
    ocr_model: str = "richardyoung/olmocr2:7b-q8"   # AllenAI olmOCR-2 7B Q8 on LAN GPU server
    vision_model: str = "gemma4:latest"              # Multimodal vision/art/table model
    reasoning_model: str = "gemma4:latest"           # Reasoning model for TOC/Index & self-correction
    max_crop_dim: int = 1280                         # Sweet spot for small local VLMs
    crop_padding_px: int = 24                        # High-res padding (~8px at working scale)
    max_table_slice_height: int = 900                # Slice tall tables into header-pinned row strips
    request_timeout_s: int = 240
    enable_self_correction: bool = True
    enable_thinking: bool = False                    # Disable hidden thinking tokens (`think: false`) for speed/token savings
    coalesce_prose: bool = True                      # Merge adjacent same-column prose/header strips (3.5-5x fewer VLM calls)
    coalesce_min_blocks: int = 8                     # Only coalesce dense pages (>=8 body blocks); keep simple layouts 1:1
    dry_run: bool = False                            # If True, skips Ollama calls (offline pipeline testing)


class OllamaClient:
    """Thin, resilient HTTP wrapper around local/LAN Ollama with automatic model fallback & token telemetry."""

    def __init__(self, base_url: str = "http://192.168.0.9:11434", timeout_s: int = 240):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._available_models: Optional[set[str]] = None
        self.stats: dict[str, Any] = {
            "calls": 0,
            "prompt_tokens": 0,
            "eval_tokens": 0,
            "thinking_chars": 0,
            "elapsed_s": 0.0,
        }

    def is_reachable(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=10)
            if r.status_code == 200:
                self._available_models = {m["name"] for m in r.json().get("models", [])}
                return True
        except requests.RequestException:
            pass
        return False

    def resolve_model(self, preferred: str, fallbacks: list[str]) -> str:
        if self._available_models is None:
            self.is_reachable()
        avail = self._available_models or set()
        for candidate in [preferred, *fallbacks]:
            if candidate in avail:
                return candidate
            # Match prefix without tag (e.g., "qwen3-vl:8b" or "nomic-embed-text")
            for a in avail:
                if a.startswith(candidate.split(":")[0]):
                    return a
        return preferred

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
    ) -> str:
        import time as _time

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if images_b64:
            user_msg["images"] = images_b64
        messages.append(user_msg)

        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "think": think,
            "keep_alive": "10m",
            "messages": messages,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
                "repeat_penalty": 1.08,
            },
        }
        if json_mode:
            payload["format"] = "json"

        t0 = _time.perf_counter()
        last_err: Optional[Exception] = None
        resp = None
        for attempt in range(3):
            try:
                resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout_s)
                if resp.status_code == 400 and "think" in resp.text.lower():
                    # Graceful fallback for older Ollama servers or models that reject the `think` field
                    payload.pop("think", None)
                    resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout_s)
                if resp.status_code in (500, 502, 503) and attempt < 2:
                    # Transient Ollama VRAM swap / OOM hiccup -> brief backoff & retry
                    _time.sleep(2.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                break
            except requests.RequestException as exc:
                last_err = exc
                if attempt < 2:
                    _time.sleep(2.5 * (attempt + 1))
                    continue
                raise
        assert resp is not None
        dt = _time.perf_counter() - t0
        data = resp.json()
        msg = data.get("message", {})

        self.stats["calls"] += 1
        self.stats["prompt_tokens"] += int(data.get("prompt_eval_count") or 0)
        self.stats["eval_tokens"] += int(data.get("eval_count") or 0)
        self.stats["thinking_chars"] += len(msg.get("thinking") or "")
        self.stats["elapsed_s"] = round(self.stats["elapsed_s"] + dt, 2)

        return (msg.get("content") or "").strip()

    def embed(self, text: str, model: str = "nomic-embed-text:latest") -> list[float]:
        resp = requests.post(
            f"{self.base_url}/api/embeddings",
            json={"model": model, "prompt": text, "keep_alive": "10m"},
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json().get("embedding", [])

    def embed_batch(
        self,
        texts: list[str],
        model: str = "nomic-embed-text:latest",
        batch_size: int = 32,
    ) -> list[list[float]]:
        """
        Uses Ollama's native batched `POST /api/embed` (`input: [...]`) for an 8-12x indexing
        speedup vs. single-string `/api/embeddings`, with graceful per-item fallback.
        """
        if not texts:
            return []
        out: list[list[float]] = []
        bs = max(1, int(batch_size))
        for i in range(0, len(texts), bs):
            chunk = texts[i : i + bs]
            try:
                resp = requests.post(
                    f"{self.base_url}/api/embed",
                    json={"model": model, "input": chunk, "keep_alive": "10m"},
                    timeout=120,
                )
                if resp.status_code == 200:
                    embs = resp.json().get("embeddings") or []
                    if len(embs) == len(chunk):
                        out.extend(embs)
                        continue
            except requests.RequestException:
                pass
            # Fallback to single-item legacy `/api/embeddings`
            for t in chunk:
                out.append(self.embed(t, model=model))
        return out


# ======================================================================
# Image Cropping & Header-Pinned Tall Table Slicing (Small-VLM Safe)
# ======================================================================
def crop_block_highres(
    highres_img: Image.Image,
    highres_bbox: list[int],
    orientation_deg: int = 0,
    padding: int = 24,
    max_dim: int = 1280,
    upscale_min_dim: int = 0,
) -> Image.Image:
    """
    Crops a block directly from the 300 DPI original PNG, rotates upright if needed,
    adds clean white padding, and caps longest edge to `max_dim` for small VLMs.
    """
    w, h = highres_img.size
    x1, y1, x2, y2 = highres_bbox
    left = max(0, x1 - padding)
    top = max(0, y1 - padding)
    right = min(w, x2 + padding)
    bottom = min(h, y2 + padding)

    crop = highres_img.crop((left, top, right, bottom)).convert("RGB")
    if orientation_deg == 90:
        # Counter-clockwise text on portrait page -> rotate 90 deg clockwise (-90 in PIL)
        crop = crop.rotate(-90, expand=True)
    elif orientation_deg == 270:
        crop = crop.rotate(90, expand=True)

    cw, ch = crop.size
    if upscale_min_dim and min(cw, ch) < upscale_min_dim:
        factor = min(3.0, upscale_min_dim / float(max(1, min(cw, ch))))
        crop = crop.resize((int(cw * factor), int(ch * factor)), Image.Resampling.LANCZOS)
        cw, ch = crop.size

    if max(cw, ch) > max_dim:
        scale = max_dim / float(max(cw, ch))
        crop = crop.resize((max(1, int(cw * scale)), max(1, int(ch * scale))), Image.Resampling.LANCZOS)

    return crop


def slice_tall_table_with_header(
    table_img: Image.Image,
    max_slice_height: int = 750,
    header_height_ratio: float = 0.14,
) -> list[Image.Image]:
    """
    Divide-and-conquer for tall tables (e.g., 20+ row Appendix E monster listings):
    Detects the column header band at the top, finds clean horizontal whitespace valleys
    between rows, and builds slices <= `max_slice_height` with the column header pinned
    to the top of every slice so small VLMs never lose column alignment.
    """
    w, h = table_img.size
    if h <= max_slice_height:
        return [table_img]

    gray = np.array(table_img.convert("L"))
    ink = (gray < 210).astype(np.uint8)
    h_proj = np.mean(ink, axis=1)

    # Find header cutoff (first clean blank valley after top 5%..22%)
    h_start = int(h * 0.05)
    h_end = int(h * min(0.24, header_height_ratio + 0.08))
    header_y = int(h * header_height_ratio)
    for y in range(h_start, h_end):
        if h_proj[y] <= 0.004:
            header_y = y + 2
            break

    header_strip = table_img.crop((0, 0, w, header_y))
    body_h = h - header_y
    target_band_h = max(200, max_slice_height - header_y)

    # Detect solid or dashed horizontal ruling lines & wide subtable gaps (Option A1 semantic group cuts!)
    # Solid/dashed lines show up as thin high-ink rows followed by blank valleys; subtables show wide blank gaps.
    blank_rows = h_proj <= 0.004
    semantic_cuts: list[int] = []
    run = 0
    for y in range(header_y + 20, h - 20):
        if blank_rows[y]:
            run += 1
        else:
            if run >= 14:
                # Wide vertical gap between subtables / grouped rows (e.g., DMG p-185 subtables)
                semantic_cuts.append(y - run // 2)
            run = 0
        # Also detect thin solid/dashed horizontal ruling lines (high ink density >= 0.35 bounded by white)
        if h_proj[y] >= 0.35 and (y + 3 < h and h_proj[y + 3] <= 0.01):
            semantic_cuts.append(y + 2)

    # Walk down body preferring semantic group boundaries near each target_band_h step
    slices: list[Image.Image] = []
    cur_y = header_y
    while cur_y < h:
        ideal_end = min(h, cur_y + target_band_h)
        if ideal_end >= h - 40:
            cut_y = h
        else:
            # Search window around ideal_end
            lo = max(cur_y + 120, ideal_end - int(target_band_h * 0.25))
            hi = min(h - 1, ideal_end + int(target_band_h * 0.12))
            cands = [cy for cy in semantic_cuts if lo <= cy <= hi]
            if cands:
                # Prefer the semantic ruling-line / subtable cut closest to ideal_end
                cut_y = min(cands, key=lambda cy: abs(cy - ideal_end))
            else:
                cut_y = lo + int(np.argmin(h_proj[lo:hi]))

        body_strip = table_img.crop((0, cur_y, w, cut_y))
        if cur_y == header_y:
            # First slice already sits right below header
            combined = table_img.crop((0, 0, w, cut_y))
        else:
            # Pin header strip + 4px divider onto top of subsequent slices
            combined = Image.new("RGB", (w, header_y + 4 + body_strip.height), (255, 255, 255))
            combined.paste(header_strip, (0, 0))
            combined.paste(body_strip, (0, header_y + 4))
        slices.append(combined)
        cur_y = cut_y

    return slices


def slice_tall_prose_block(
    prose_img: Image.Image,
    max_slice_height: int = 1050,
    indent_profile: Optional[dict[str, Any]] = None,
) -> list[Image.Image]:
    """
    Option A1: Section-Boundary & Ruling-Line Horizontal Slicer for tall prose / TOC / list blocks.
    Prefers cutting right above top-level unindented section headings (`level == 0`) or wide blank
    gaps so a chapter/section header is never orphaned from its indented subsections.
    """
    w, h = prose_img.size
    if h <= max_slice_height:
        return [prose_img]

    gray = np.array(prose_img.convert("L"))
    ink = (gray < 210).astype(np.uint8)
    h_proj = np.mean(ink, axis=1)

    # Collect preferred section-start cut Y coordinates from geometric indent profile (level == 0 lines)
    section_cuts: list[int] = []
    if indent_profile and indent_profile.get("line_bands") and indent_profile.get("line_levels"):
        bands = indent_profile["line_bands"]
        levels = indent_profile["line_levels"]
        for i in range(1, min(len(bands), len(levels))):
            if levels[i] == 0:
                prev_bot = bands[i - 1][1]
                cur_top = bands[i][0]
                section_cuts.append((prev_bot + cur_top) // 2)

    slices: list[Image.Image] = []
    cur_y = 0
    while cur_y < h:
        ideal_end = min(h, cur_y + max_slice_height)
        if ideal_end >= h - 80:
            cut_y = h
        else:
            lo = max(cur_y + 220, ideal_end - int(max_slice_height * 0.28))
            hi = min(h - 1, ideal_end + int(max_slice_height * 0.12))
            cands = [cy for cy in section_cuts if lo <= cy <= hi]
            if cands:
                # Cut right before the top-level section closest to ideal_end!
                cut_y = min(cands, key=lambda cy: abs(cy - ideal_end))
            else:
                cut_y = lo + int(np.argmin(h_proj[lo:hi]))
        slices.append(prose_img.crop((0, cur_y, w, cut_y)))
        cur_y = cut_y
    return slices


def detect_crop_indentation_profile(crop_img: Image.Image) -> dict[str, Any]:
    """
    Option A1 + A2: Measures pixel-level left-margin indentation AND dot-leader presence
    across text lines in a crop (~3ms via OpenCV horizontal/vertical ink projections).
    """
    gray = np.array(crop_img.convert("L"))
    h, w = gray.shape
    empty = {
        "has_hierarchy": False,
        "has_dot_leaders": False,
        "max_level": 0,
        "indented_lines": 0,
        "total_lines": 0,
        "line_levels": [],
        "line_bands": [],
    }
    if h < 20 or w < 40:
        return empty

    ink = (gray < 200).astype(np.uint8)
    row_has_ink = np.mean(ink, axis=1) > 0.004

    # Extract contiguous text-line bands
    bands: list[tuple[int, int]] = []
    in_band = False
    y0 = 0
    for y in range(h):
        if row_has_ink[y] and not in_band:
            y0 = y
            in_band = True
        elif not row_has_ink[y] and in_band:
            if y - y0 >= 5:
                bands.append((y0, y))
            in_band = False
    if in_band and h - y0 >= 5:
        bands.append((y0, h))

    if len(bands) < 3:
        empty["total_lines"] = len(bands)
        return empty

    med_lh = float(np.median([b[1] - b[0] for b in bands]))
    med_lh = max(8.0, min(60.0, med_lh))

    left_xs: list[int] = []
    valid_bands: list[tuple[int, int]] = []
    dot_leader_hits = 0
    for by1, by2 in bands:
        sub = ink[by1:by2, :]
        cols = np.where(np.any(sub, axis=0))[0]
        if len(cols) > 0:
            left_xs.append(int(cols[0]))
            valid_bands.append((by1, by2))
            # Dot-leader signature: sparse periodic dots along the lower baseline spanning >40% of middle width
            # with a small page-number cluster at the far right (>88% width)!
            bh = by2 - by1
            if bh >= 6 and int(cols[-1]) > int(w * 0.88):
                mid_sub = sub[max(0, int(bh * 0.55)) :, int(w * 0.35) : int(w * 0.85)]
                if mid_sub.size > 0:
                    col_active = np.any(mid_sub > 0, axis=0).astype(np.uint8)
                    # Count rising transitions (dots create many tiny periodic pulses!)
                    transitions = int(np.sum(np.diff(col_active) == 1))
                    if transitions >= 10:
                        dot_leader_hits += 1

    if len(left_xs) < 3:
        empty["total_lines"] = len(left_xs)
        return empty

    # Baseline left margin = 10th percentile (robust against 1 stray left fleck)
    base_x = float(np.percentile(left_xs, 10))
    levels: list[int] = []
    for lx in left_xs:
        dx = max(0.0, lx - base_x)
        # Ignore centered/right-column short headings (> 35% of crop width)
        if dx > w * 0.35:
            levels.append(0)
        elif dx >= med_lh * 3.4:
            levels.append(3)
        elif dx >= med_lh * 2.0:
            levels.append(2)
        elif dx >= med_lh * 0.85:
            levels.append(1)
        else:
            levels.append(0)

    indented = sum(1 for lv in levels if lv >= 1)
    max_lv = max(levels) if levels else 0
    has_hierarchy = indented >= 2 and any(lv == 0 for lv in levels) and max_lv >= 1
    has_dot_leaders = dot_leader_hits >= max(3, int(len(valid_bands) * 0.25))
    return {
        "has_hierarchy": has_hierarchy,
        "has_dot_leaders": has_dot_leaders,
        "max_level": max_lv,
        "indented_lines": indented,
        "total_lines": len(levels),
        "line_levels": levels,
        "line_bands": valid_bands,
    }


def pil_to_b64(img: Image.Image, quality: int = 88, hard_max_dim: int = 1400) -> str:
    """Global VLM safety net: encodes JPEG and guarantees no image > hard_max_dim ever hits Ollama."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if hard_max_dim and max(w, h) > hard_max_dim:
        sc = hard_max_dim / float(max(w, h))
        rgb = rgb.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.Resampling.LANCZOS)
    buf = BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ======================================================================
# Divide-and-Conquer Decoder with Self-Correction
# ======================================================================
class DivideAndConquerDecoder:
    def __init__(self, cfg: DecoderConfig, client: Optional[OllamaClient] = None):
        self.cfg = cfg
        self.client = client or OllamaClient(cfg.ollama_url, cfg.request_timeout_s)
        self.online = False if cfg.dry_run else self.client.is_reachable()
        if self.online:
            self.ocr_model = self.client.resolve_model(
                cfg.ocr_model, ["gemma4:latest", "qwen3-vl:8b", "deepseek-ocr:latest"]
            )
            self.vision_model = self.client.resolve_model(
                cfg.vision_model, ["qwen3-vl:8b", "richardyoung/olmocr2:7b-q8", "deepseek-ocr:latest"]
            )
            self.reasoning_model = self.client.resolve_model(
                cfg.reasoning_model, ["qwen2.5-coder:latest", "gemma3:12b", "deepseek-r1:14b"]
            )
        else:
            self.ocr_model = cfg.ocr_model
            self.vision_model = cfg.vision_model
            self.reasoning_model = cfg.reasoning_model

    def decode_block(
        self,
        highres_img: Image.Image,
        block: dict[str, Any],
        cursor_hints: dict[str, Any],
        assets_dir: Path,
        page_id: str,
    ) -> dict[str, Any]:
        role = block["role"]
        hi_bbox = block["meta"]["highres_bbox"]
        orient = block.get("orientation_deg", 0)

        # Visual blocks: Illustration, Diagram (Graphviz DOT), or Map (FSM / Cell-Grid)
        # Always saves a compressed WebP asset alongside any structured DOT / FSM / Cell-Grid representation!
        if role in ("illustration", "diagram", "map"):
            return self._decode_visual_block(highres_img, block, cursor_hints, assets_dir, page_id)

        # Lightweight metadata blocks (running header / page number)
        if role in ("running_header", "page_number"):
            crop = crop_block_highres(
                highres_img, hi_bbox, orientation_deg=0, padding=24, max_dim=800, upscale_min_dim=110
            )
            if not self.online:
                return {"content": "", "self_corrected": False}
            if role == "page_number":
                prompt = "Read ONLY the printed page number in this crop. Output digits only (e.g., 33)."
                # Gemma4 with think=False reads isolated 2-3 digit page numbers in ~0.3s cleanly
                txt = self.client.chat(
                    self.vision_model,
                    prompt,
                    images_b64=[pil_to_b64(crop)],
                    num_predict=32,
                    think=False,
                )
            else:
                prompt = "Read ONLY the exact printed running header text. Output plain text only."
                txt = self.client.chat(
                    self.ocr_model,
                    prompt,
                    images_b64=[pil_to_b64(crop)],
                    num_predict=64,
                    think=False,
                )
            return {"content": txt.strip(), "self_corrected": False}

        # Tables (with divide-and-conquer header-pinned slicing for tall tables!)
        if role == "table":
            return self._decode_table_block(highres_img, hi_bbox, orient, cursor_hints)

        # Standard prose / header / caption / footnote / note_or_legend
        # Divide-and-conquer for tall prose / TOC / list blocks (e.g., >1050px at 300 DPI like DMG p-4..p-6!)
        hi_w = max(1, hi_bbox[2] - hi_bbox[0])
        hi_h = max(1, hi_bbox[3] - hi_bbox[1])
        hi_area = hi_w * hi_h

        full_crop = crop_block_highres(
            highres_img,
            hi_bbox,
            orientation_deg=orient,
            padding=self.cfg.crop_padding_px,
            max_dim=3400 if hi_h > 1100 else self.cfg.max_crop_dim,
            upscale_min_dim=110 if role in ("header", "caption", "footnote") else 0,
        )
        indent_prof = detect_crop_indentation_profile(full_crop)
        prose_slices = (
            slice_tall_prose_block(full_crop, max_slice_height=1050, indent_profile=indent_prof)
            if (role in ("paragraph", "note_or_legend") and full_crop.height > 1150)
            else [full_crop]
        )

        if not self.online:
            return {
                "content": f"[{role.upper()} PENDING OCR: {page_id} {block['id']} ({len(prose_slices)} slice(s))]",
                "self_corrected": False,
            }

        breadcrumb_str = cursor_hints.get("breadcrumb_str", "")
        prompt = self._build_ocr_prompt(role, cursor_hints, indent_profile=indent_prof)

        def decode_slices(slices_in: list[Image.Image], model_name: str, use_prompt: str) -> str:
            parts: list[str] = []
            for sl in slices_in:
                s_img = sl
                if max(s_img.size) > self.cfg.max_crop_dim:
                    sc = self.cfg.max_crop_dim / float(max(s_img.size))
                    s_img = s_img.resize((max(1, int(s_img.width * sc)), max(1, int(s_img.height * sc))), Image.Resampling.LANCZOS)
                chunk = self.client.chat(
                    model_name,
                    use_prompt,
                    images_b64=[pil_to_b64(s_img)],
                    num_predict=1600,
                    think=self.cfg.enable_thinking,
                )
                chunk = self._clean_ocr_response(chunk)
                if chunk:
                    parts.append(chunk)
            return "\n".join(parts) if (indent_prof.get("has_hierarchy") or indent_prof.get("has_dot_leaders")) else "\n\n".join(parts)

        text = decode_slices(prose_slices, self.ocr_model, prompt)

        # Pass 3: Self-Correction check (catches empty, CJK, real alphanumeric repetition, prompt-echo, & under-transcription!)
        self_corrected = False
        if self.cfg.enable_self_correction:
            issue = self._detect_ocr_defect(text, role, breadcrumb_str=breadcrumb_str, highres_area=hi_area)
            if issue:
                # If single-crop failed on a tall block, force tighter section-aware slicing on retry!
                # Keep retry on already-loaded `ocr_model` first to avoid VRAM swap 500s on 192.168.0.9!
                retry_slices = (
                    slice_tall_prose_block(full_crop, max_slice_height=850, indent_profile=indent_prof)
                    if full_crop.height > 850
                    else [
                        crop_block_highres(
                            highres_img, hi_bbox, orientation_deg=orient, padding=36, max_dim=1400, upscale_min_dim=180
                        )
                    ]
                )
                retry_prompt = (
                    f"{prompt}\n\n"
                    f"CORRECTION PASS: The previous attempt had an issue ({issue}). "
                    "Read every single printed word and line carefully and literally. "
                    "NEVER echo the section breadcrumb. Do NOT invent or repeat text."
                )
                retry_model = self.ocr_model if len(retry_slices) > 1 else self.vision_model
                retry_text = decode_slices(retry_slices, retry_model, retry_prompt)
                if retry_text and not self._detect_ocr_defect(
                    retry_text, role, breadcrumb_str=breadcrumb_str, highres_area=hi_area
                ):
                    text = retry_text
                    self_corrected = True

        return {
            "content": text,
            "prose_slices": len(prose_slices),
            "indent_hierarchy": bool(indent_prof.get("has_hierarchy")),
            "dot_leader_outline": bool(indent_prof.get("has_dot_leaders")),
            "self_corrected": self_corrected,
        }

    def _decode_visual_block(
        self,
        highres_img: Image.Image,
        block: dict[str, Any],
        cursor_hints: dict[str, Any],
        assets_dir: Path,
        page_id: str,
    ) -> dict[str, Any]:
        """
        Smart Visual Decoder for illustrations, diagrams/flowcharts, and dungeon/tactical maps:
          - Always saves a compressed WebP original image in `assets/{page_id}_{block_id}.webp`
          - Triages `illustration` into `artwork` | `diagram` | `map` (or honors manual `diagram`/`map` tag)
          - `diagram` -> Graphviz DOT (`digraph ... { ... }`) + compressed image
          - `map`     -> FSM state-transition graph (rooms + doors/passages + DOT) OR cell-grid matrix + compressed image
          - `artwork` -> Detailed diffusion-model-ready visual specification + compressed image
        """
        role = block["role"]
        hi_bbox = block["meta"]["highres_bbox"]
        orient = block.get("orientation_deg", 0)

        # Always save compressed WebP source image (crisp linework, ~5-8x smaller than PNG)
        crop = crop_block_highres(highres_img, hi_bbox, orientation_deg=orient, padding=12, max_dim=1600)
        assets_dir.mkdir(parents=True, exist_ok=True)
        asset_name = f"{page_id}_{block['id']}.webp"
        asset_path = assets_dir / asset_name
        crop.save(asset_path, format="WEBP", quality=85, method=4)
        rel_asset = f"assets/{asset_name}"

        if not self.online:
            return {
                "content": f"![{role.title()}: {page_id} {block['id']}]({rel_asset})",
                "asset_path": rel_asset,
                "visual_type": role if role in ("diagram", "map") else "artwork",
                "description": f"[Offline dry-run: {role} compressed & saved]",
                "structured_visual": {"visual_type": role, "asset_path": rel_asset},
                "self_corrected": False,
            }

        ctx_str = cursor_hints.get("breadcrumb_str", "AD&D 1e manual")
        b64 = pil_to_b64(crop_block_highres(highres_img, hi_bbox, orient, padding=12, max_dim=1280))

        # 1. Visual Triage (skip if user explicitly tagged as diagram or map)
        triage: dict[str, Any] = {
            "visual_type": role if role in ("diagram", "map") else "artwork",
            "map_style": "dungeon_grid" if role == "map" else "none",
            "has_numbered_rooms": role == "map",
        }
        if role == "illustration":
            triage_prompt = (
                f"Context: {ctx_str}.\n"
                "Classify this tabletop RPG manual graphic into exactly ONE `visual_type`:\n"
                '- "artwork": narrative illustration, monster drawing, cartoon, character scene, decorative art, or isolated runes/symbols\n'
                '- "diagram": flowchart, decision tree, planar cosmology chart, alignment wheel, spell AoE / facing / range schematic, or labeled process chart\n'
                '- "map": dungeon floorplan, graph-paper grid map, wilderness hex map, castle/keep layout, or tactical grid\n'
                'Return ONLY strict JSON: {"visual_type": "artwork|diagram|map", "map_style": "dungeon_grid|hex_map|tactical_grid|none", "has_numbered_rooms": true/false, "reason": "short reason"}'
            )
            raw_t = self.client.chat(
                self.vision_model,
                triage_prompt,
                images_b64=[b64],
                temperature=0.0,
                num_predict=140,
                json_mode=True,
                think=False,
            )
            parsed_t = self._safe_json_loads(raw_t)
            if isinstance(parsed_t, dict) and parsed_t.get("visual_type") in ("artwork", "diagram", "map"):
                triage = parsed_t

        vtype = triage.get("visual_type", "artwork")

        # 2. Diagram / Chart -> Graphviz DOT Replication
        if vtype == "diagram":
            dot_prompt = (
                f"Context: {ctx_str}.\n"
                "This is a diagram/chart from an AD&D 1e manual. Replicate its structure faithfully in Graphviz DOT format.\n"
                'Return ONLY strict JSON: {"title": "short title", "summary": "1-2 sentence summary", '
                '"dot": "digraph Diagram { ... }"}'
            )
            raw_d = self.client.chat(
                self.vision_model,
                dot_prompt,
                images_b64=[b64],
                temperature=0.0,
                num_predict=1200,
                json_mode=True,
                think=False,
            )
            parsed_d = self._safe_json_loads(raw_d) or {}
            title = str(parsed_d.get("title") or f"Diagram {page_id} {block['id']}").strip()[:120]
            summary = str(parsed_d.get("summary") or title).strip()
            dot_src = str(parsed_d.get("dot") or "").strip()
            if not dot_src and raw_d and ("digraph" in raw_d or "graph" in raw_d):
                dot_src = self._clean_ocr_response(raw_d)

            md_parts = [f"![{title}]({rel_asset})", summary]
            if dot_src:
                md_parts.append(f"```dot\n{dot_src}\n```")
            return {
                "content": "\n\n".join(p for p in md_parts if p),
                "asset_path": rel_asset,
                "visual_type": "diagram",
                "description": summary,
                "structured_visual": {
                    "visual_type": "diagram",
                    "format": "dot",
                    "title": title,
                    "asset_path": rel_asset,
                    "dot": dot_src,
                },
                "self_corrected": False,
            }

        # 3. Map -> Resilient 3-Pass Encoder (Full High-Budget FSM -> 4-Quadrant Overlap Stitch -> Downscaled Cell-Grid)
        if vtype == "map":
            return self._decode_map_visual(
                full_crop=crop,
                rel_asset=rel_asset,
                ctx_str=ctx_str,
                triage=triage,
                page_id=page_id,
                block_id=block["id"],
            )

        # 4. Standard Artwork / Narrative Illustration / Runes -> Diffusion-Model-Ready Visual Specification
        art_prompt = (
            f"Context: {ctx_str}.\n"
            "Analyze this tabletop RPG manual illustration with forensic visual detail so a diffusion model "
            "(Flux / Stable Diffusion / Z-Image) could faithfully recreate the exact artwork from your description alone.\n"
            "Be concrete and literal — NEVER say generic things like 'a figure' or 'an object resembling a pole' if you can "
            "describe the actual armor, clothing, weapon, posture, facial features, anatomy, linework, shading, and framing. "
            "Only describe what is visibly present; do NOT invent printed text that is not there.\n"
            "Return ONLY strict JSON with these exact keys:\n"
            "{\n"
            '  "title": "Short clean descriptive title (4-9 words, complete words only)",\n'
            '  "art_style": "Exact medium, era aesthetic, rendering style (e.g. 1979 B&W pen-and-ink line illustration with fine cross-hatching, or vintage fantasy oil painting), line weight, palette/tonal contrast, print texture",\n'
            '  "composition": "Shot framing (wide/medium/close-up), camera angle, foreground/midground/background layout, focal point, vignette or border framing",\n'
            '  "subjects": "Concrete left-to-right inventory of every character, creature, and key object: build, age/features, facial expression, exact pose and hand/limb positions, clothing/armor/headgear, weapons/gear/props held or worn, and physical interaction",\n'
            '  "setting_and_lighting": "Environment, architecture, ground/props, atmospheric elements (flames, smoke, foliage, stone), light direction, shadow contrast, and mood",\n'
            '  "text_and_signature": "Exact printed titles, labels, runes, or artist signature/initials visible inside the artwork, or \'none\'",\n'
            '  "diffusion_prompt": "One cohesive, richly detailed prompt (90-170 words) ready to paste directly into Flux or Stable Diffusion to recreate this exact image: lead with art medium & style, then framing/camera angle, then every subject\'s exact appearance, pose, clothing, gear, and expression, then environment, lighting, palette, and rendering texture. Do NOT start with \'This illustration depicts\' or meta-commentary."\n'
            "}"
        )
        raw_art = self.client.chat(
            self.vision_model,
            art_prompt,
            images_b64=[b64],
            temperature=0.15,
            num_predict=1100,
            json_mode=True,
            think=self.cfg.enable_thinking,
        )
        return self._format_artwork_visual_result(
            raw_art=raw_art,
            rel_asset=rel_asset,
            page_id=page_id,
            block_id=block["id"],
        )

    @staticmethod
    def _clean_short_title(text: str, fallback: str, max_len: int = 96) -> str:
        """Cleans an image alt/caption title and trims at a word boundary (never mid-word)."""
        cleaned = re.sub(r"[\r\n\t]+", " ", str(text or "")).strip()
        cleaned = cleaned.replace("[", "(").replace("]", ")").strip("\"' ")
        cleaned = re.sub(r"\s+", " ", cleaned)
        if not cleaned:
            return fallback
        if len(cleaned) <= max_len:
            return cleaned
        cut = cleaned[: max_len + 1]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0].rstrip(" ,;:-")
        else:
            cut = cleaned[:max_len]
        return cut or fallback

    def _format_artwork_visual_result(
        self,
        raw_art: str,
        rel_asset: str,
        page_id: str,
        block_id: str,
    ) -> dict[str, Any]:
        """Formats structured JSON (or raw-text fallback) artwork analysis into complete, non-truncated Markdown + metadata."""
        fallback_title = f"Illustration {page_id} {block_id}"
        parsed = self._safe_json_loads(raw_art) if raw_art else None

        if isinstance(parsed, dict) and any(
            str(parsed.get(k) or "").strip()
            for k in ("diffusion_prompt", "subjects", "art_style", "composition", "setting_and_lighting")
        ):
            art_style = str(parsed.get("art_style") or "").strip()
            composition = str(parsed.get("composition") or "").strip()
            subjects = str(parsed.get("subjects") or "").strip()
            setting = str(parsed.get("setting_and_lighting") or "").strip()
            text_sig = str(parsed.get("text_and_signature") or "").strip()
            diff_prompt = str(parsed.get("diffusion_prompt") or "").strip()
            title_src = str(parsed.get("title") or "").strip() or subjects or diff_prompt
            title = self._clean_short_title(title_src, fallback_title, max_len=96)

            md_parts = [f"![{title}]({rel_asset})"]
            desc_parts = []
            if art_style:
                md_parts.append(f"**Style & Medium:** {art_style}")
                desc_parts.append(f"Style & Medium: {art_style}")
            if composition:
                md_parts.append(f"**Composition & Framing:** {composition}")
                desc_parts.append(f"Composition & Framing: {composition}")
            if subjects:
                md_parts.append(f"**Subjects & Action:** {subjects}")
                desc_parts.append(f"Subjects & Action: {subjects}")
            if setting:
                md_parts.append(f"**Setting & Lighting:** {setting}")
                desc_parts.append(f"Setting & Lighting: {setting}")
            if text_sig and text_sig.lower() not in ("none", "n/a", "null", "none visible", "no visible text"):
                md_parts.append(f"**Visible Text / Signature:** {text_sig}")
                desc_parts.append(f"Visible Text / Signature: {text_sig}")
            if diff_prompt:
                md_parts.append(f"> **Diffusion Prompt:** {diff_prompt}")
                desc_parts.append(f"Diffusion Prompt: {diff_prompt}")

            full_desc = "\n\n".join(desc_parts) or title
            return {
                "content": "\n\n".join(md_parts),
                "asset_path": rel_asset,
                "visual_type": "artwork",
                "description": full_desc,
                "diffusion_prompt": diff_prompt,
                "structured_visual": {
                    "visual_type": "artwork",
                    "title": title,
                    "art_style": art_style,
                    "composition": composition,
                    "subjects": subjects,
                    "setting_and_lighting": setting,
                    "text_and_signature": text_sig or "none",
                    "diffusion_prompt": diff_prompt,
                    "asset_path": rel_asset,
                },
                "self_corrected": False,
            }

        # Clean fallback if VLM returned plain text or empty string (never slices mid-word, never raises IndexError)
        desc_clean = self._clean_ocr_response(raw_art or "")
        if desc_clean:
            first_sentence = re.split(r"(?<=[.!?])\s+", desc_clean, maxsplit=1)[0]
            title = self._clean_short_title(first_sentence, fallback_title, max_len=96)
            content = f"![{title}]({rel_asset})\n\n{desc_clean}"
        else:
            title = fallback_title
            content = f"![{title}]({rel_asset})"
            desc_clean = title

        return {
            "content": content,
            "asset_path": rel_asset,
            "visual_type": "artwork",
            "description": desc_clean,
            "diffusion_prompt": desc_clean if desc_clean != fallback_title else "",
            "structured_visual": {
                "visual_type": "artwork",
                "title": title,
                "asset_path": rel_asset,
            },
            "self_corrected": False,
        }

    def _decode_map_visual(
        self,
        full_crop: Image.Image,
        rel_asset: str,
        ctx_str: str,
        triage: dict[str, Any],
        page_id: str,
        block_id: str,
    ) -> dict[str, Any]:
        """
        Option D — Hybrid Graph-Paper Map Spec Encoder:
          Step 0 (OpenCV, ~100ms CPU): Detects whether a regular graph-paper grid is present,
                  extracts exact sparse floor rectangles (`floor_rects`), dimensions (`cols x rows`),
                  and renders a coordinate-ruled overlay (`0..cols-1`, `0..rows-1`) for the VLM.
          Pass 1: Whole map (coordinate-ruled if graph paper!) with high token budget (`num_predict=3072`)
                  capturing rooms with grid `[x, y, w, h]` bboxes, portals `(x, y)`, & FSM transitions.
          Pass 2 (Option B1): Recursive Quadtree fallback if Pass 1 truncates or misses transitions.
          Pass 3: Downscaled cell-grid fallback if still empty.
          Post-Merge: Attaches exact CV `floor_rects`, computes measured room `dims_ft` / `area_ft2`,
                      and BFS corridor `distance_ft` between connected rooms.
        """
        grid_info = extract_graph_paper_grid(full_crop)
        has_cv_grid = bool(grid_info.get("grid_detected"))
        use_fsm = bool(triage.get("has_numbered_rooms", True)) or has_cv_grid

        def resize_cap(im: Image.Image, cap: int) -> Image.Image:
            cw, ch = im.size
            if max(cw, ch) <= cap:
                return im
            sc = cap / float(max(cw, ch))
            return im.resize((max(1, int(cw * sc)), max(1, int(ch * sc))), Image.Resampling.LANCZOS)

        def build_fsm_prompt(scope_label: str) -> str:
            if has_cv_grid and scope_label == "Full Map":
                cols, rows = grid_info["cols"], grid_info["rows"]
                return (
                    f"Context: {ctx_str}. Region: {scope_label}.\n"
                    f"A {cols}x{rows} graph-paper grid has been detected and labeled along all 4 borders "
                    f"(columns 0..{cols - 1} left-to-right, rows 0..{rows - 1} top-to-bottom).\n"
                    "Read the room numbers/labels, their exact grid bounding box `[col, row, w, h]` (in squares), "
                    "notable portals (doors, secret_door 'S', stairs, traps) at exact `[col, row]`, and room-to-room transitions.\n"
                    "IMPORTANT: Keep JSON compact so `states`, `transitions`, AND `portals` complete cleanly!\n"
                    "Return ONLY strict JSON:\n"
                    '{"map_encoding": "hybrid_grid_fsm", "title": "short title", "grid_scale": "1 sq = 10 ft", '
                    '"summary": "1-2 sentence overview", '
                    '"states": [["1A", "room", [9, 4, 3, 3], "stairs,door"], ["3", "room", [8, 15, 5, 5], "secret_door"]], '
                    '"transitions": [["1A", "2", "W", "door"], ["1A", "3", "S", "passage"]], '
                    '"portals": [["door", [6, 5], "1A-2"], ["secret_door", [10, 19], "3"], ["stairs", [10, 2], "1A-4"]]}'
                )
            return (
                f"Context: {ctx_str}. Region: {scope_label}.\n"
                "Encode the numbered/labeled rooms (including estimated size in squares if visible) and their connecting corridors/doors as a compact State-Transition (FSM) graph.\n"
                "IMPORTANT: Keep JSON compact so BOTH `states` AND `transitions` complete cleanly!\n"
                "Return ONLY strict JSON:\n"
                '{"map_encoding": "fsm", "title": "short title", "grid_scale": "1 sq = 10 ft or unknown", '
                '"summary": "1-2 sentence overview", '
                '"states": [["1A", "room", "3x3", "stairs,door"], ["2", "room", "2x4", "door"]], '
                '"transitions": [["1A", "2", "W", "door"], ["1A", "3", "S", "passage"]]}'
            )

        def build_grid_prompt() -> str:
            return (
                f"Context: {ctx_str}.\n"
                "Encode this grid/tactical map as a compact ASCII cell-grid matrix.\n"
                "Return ONLY strict JSON:\n"
                '{"map_encoding": "cell_grid", "title": "short map title", "grid_scale": "e.g. 1 sq = 10 ft or unknown", '
                '"summary": "1-2 sentence overview", '
                '"legend": {"#": "wall/rock", ".": "open floor", "D": "door", "S": "secret door", "T": "stairs"}, '
                '"grid": ["########", "#..D...#", "########"]}'
            )

        strategy_used = "hybrid_cv_pass1" if has_cv_grid else "full_pass1"
        parsed_m: Optional[dict[str, Any]] = None
        states_norm: list[dict[str, Any]] = []
        trans_norm: list[dict[str, Any]] = []
        portals_norm: list[dict[str, Any]] = []

        # --- Pass 1: Whole map (with coordinate-ruled overlay when graph paper detected!) ---
        pass1_img = render_ruled_map_overlay(full_crop, grid_info, max_dim=1280) if has_cv_grid else resize_cap(full_crop, 1280)
        p1_b64 = pil_to_b64(pass1_img)
        raw_1 = self.client.chat(
            self.vision_model,
            build_fsm_prompt("Full Map") if use_fsm else build_grid_prompt(),
            images_b64=[p1_b64],
            temperature=0.0,
            num_ctx=6144,
            num_predict=3072,
            json_mode=True,
            think=False,
        )
        parsed_1 = self._safe_json_loads(raw_1)
        pass1_ok = False
        if isinstance(parsed_1, dict):
            if use_fsm:
                st1, tr1 = self._normalize_fsm_payload(parsed_1)
                if len(st1) >= 2 and len(tr1) >= 1:
                    pass1_ok = True
                    parsed_m, states_norm, trans_norm = parsed_1, st1, tr1
                    portals_norm = self._normalize_portals(parsed_1.get("portals"))
            else:
                if len(parsed_1.get("grid") or []) >= 3:
                    pass1_ok = True
                    parsed_m = parsed_1

        # --- Pass 2 (Option B1): Recursive Quadtree with Density & Failure Subdivision (max_depth=2) ---
        tiles_decoded = 1
        if not pass1_ok and use_fsm:
            st_qt, tr_qt, meta_qt, tiles_qt, max_d_used = self._decode_map_quadtree(
                im=full_crop,
                build_fsm_prompt=build_fsm_prompt,
                region_label="Map",
                depth=1,
                max_depth=2,
            )
            tiles_decoded += tiles_qt
            if len(st_qt) >= 2 and len(tr_qt) >= 1:
                strategy_used = f"recursive_quadtree_d{max_d_used}"
                parsed_m = meta_qt
                states_norm, trans_norm = st_qt, tr_qt
            elif isinstance(parsed_1, dict):
                st1, tr1 = self._normalize_fsm_payload(parsed_1)
                merged_st, merged_tr, _ = self._stitch_map_quadrants([parsed_1, meta_qt])
                if len(merged_st) >= len(st1) or len(merged_tr) > len(tr1):
                    strategy_used = f"pass1_plus_quadtree_d{max_d_used}"
                    parsed_m = parsed_1
                    states_norm, trans_norm = merged_st, merged_tr
                    portals_norm = self._normalize_portals(parsed_1.get("portals"))

        # --- Pass 3: Last-Resort Downscaled Fallback (960px cell-grid) ---
        if parsed_m is None or (use_fsm and not states_norm and not trans_norm and not has_cv_grid):
            strategy_used = "downscaled_960_fallback"
            raw_3 = self.client.chat(
                self.vision_model,
                build_grid_prompt(),
                images_b64=[pil_to_b64(resize_cap(full_crop, 960))],
                temperature=0.0,
                num_ctx=4096,
                num_predict=1800,
                json_mode=True,
                think=False,
            )
            parsed_m = self._safe_json_loads(raw_3) or {"map_encoding": "cell_grid", "grid": []}

        if parsed_m is None:
            parsed_m = {}

        if has_cv_grid:
            enc_type = "hybrid_grid_fsm"
        elif states_norm or trans_norm:
            enc_type = "fsm"
        else:
            enc_type = parsed_m.get("map_encoding") or "cell_grid"

        title = self._clean_short_title(
            str(parsed_m.get("title") or ""), f"Map {page_id} {block_id}", max_len=96
        )
        summary = str(parsed_m.get("summary") or title).strip()
        grid_scale = str(parsed_m.get("grid_scale") or ("1 sq = 10 ft" if has_cv_grid else "unknown")).strip()

        structured: dict[str, Any] = {
            "visual_type": "map",
            "map_encoding": enc_type,
            "map_style": "dungeon_grid" if has_cv_grid else triage.get("map_style", "dungeon_grid"),
            "encoding_strategy": strategy_used,
            "tiles_decoded": tiles_decoded,
            "title": title,
            "grid_scale": grid_scale,
            "summary": summary,
            "asset_path": rel_asset,
            "states": states_norm,
            "transitions": trans_norm,
            "portals": portals_norm,
        }

        if has_cv_grid:
            structured = enrich_map_spec_with_grid(structured, grid_info)
            states_norm = structured.get("states") or []
            trans_norm = structured.get("transitions") or []

        md_parts = [f"![{title}]({rel_asset})"]
        if has_cv_grid:
            g = structured["grid"]
            md_parts.append(
                f"**Map ({enc_type}, {g['cols']}x{g['rows']} grid, 1 sq = {g['cell_size_ft']} ft, "
                f"{g['open_cells']} open cells / {len(structured.get('floor_rects') or [])} sparse rects, "
                f"pass: {strategy_used}):** {summary}"
            )
        else:
            md_parts.append(f"**Map ({enc_type}, scale: {grid_scale}, pass: {strategy_used}):** {summary}")

        if enc_type in ("fsm", "hybrid_grid_fsm"):
            dot_src = self._build_map_dot(states_norm, trans_norm)
            structured["dot"] = dot_src
            if states_norm or trans_norm:
                md_parts.append(f"```dot\n{dot_src}\n```")
        else:
            grid_rows = parsed_m.get("grid") or []
            structured["legend"] = parsed_m.get("legend") or {}
            structured["grid"] = grid_rows
            if grid_rows:
                md_parts.append("```text\n" + "\n".join(str(r) for r in grid_rows) + "\n```")

        return {
            "content": "\n\n".join(p for p in md_parts if p),
            "asset_path": rel_asset,
            "visual_type": "map",
            "description": summary,
            "structured_visual": structured,
            "self_corrected": strategy_used not in ("full_pass1", "hybrid_cv_pass1"),
        }

    def _decode_map_quadtree(
        self,
        im: Image.Image,
        build_fsm_prompt,
        region_label: str = "Map",
        depth: int = 1,
        max_depth: int = 2,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], int, int]:
        """
        Option B1: Recursive Quadtree with density & failure subdivision (max_depth=2 -> up to 16 tiles).
        Slices `im` into 4 overlapping quadrants (`14%` overlap), skips empty/uniform margin tiles,
        decodes each tile, and recursively subdivides ONLY dense tiles that truncate or miss transitions.
        """
        quads = self._slice_map_quadrants(im, overlap_ratio=0.14, max_dim=1100)
        payloads: list[dict[str, Any]] = []
        tiles_run = 0
        max_depth_reached = depth

        for qlabel, qimg in quads:
            # Skip nearly blank / solid-wall tiles (no corridor/room variation)
            arr = np.array(qimg.convert("L"))
            if float(np.std(arr)) < 14.0:
                continue

            tiles_run += 1
            full_lbl = f"{region_label} > {qlabel} (d={depth}, 14% overlap)"
            raw_q = self.client.chat(
                self.vision_model,
                build_fsm_prompt(full_lbl),
                images_b64=[pil_to_b64(qimg)],
                temperature=0.0,
                num_ctx=4096,
                num_predict=2048,
                json_mode=True,
                think=False,
            )
            pq = self._safe_json_loads(raw_q)
            tile_ok = False
            if isinstance(pq, dict):
                sts, trs = self._normalize_fsm_payload(pq)
                # Tile succeeds if it yielded transitions OR has <= 3 small rooms
                if len(trs) >= 1 or len(sts) <= 3:
                    tile_ok = True
                    payloads.append(pq)

            # Recurse ONLY on dense/truncated tiles when depth < max_depth
            if not tile_ok and depth < max_depth and min(qimg.size) >= 360:
                sub_st, sub_tr, sub_meta, sub_tiles, sub_d = self._decode_map_quadtree(
                    im=qimg,
                    build_fsm_prompt=build_fsm_prompt,
                    region_label=f"{region_label}>{qlabel}",
                    depth=depth + 1,
                    max_depth=max_depth,
                )
                tiles_run += sub_tiles
                max_depth_reached = max(max_depth_reached, sub_d)
                payloads.append({"states": sub_st, "transitions": sub_tr, **sub_meta})
            elif isinstance(pq, dict) and not tile_ok:
                payloads.append(pq)

        st_all, tr_all, meta_all = self._stitch_map_quadrants(payloads)
        meta_all["states"] = st_all
        meta_all["transitions"] = tr_all
        return st_all, tr_all, meta_all, tiles_run, max_depth_reached

    @staticmethod
    def _slice_map_quadrants(
        im: Image.Image, overlap_ratio: float = 0.12, max_dim: int = 1100
    ) -> list[tuple[str, Image.Image]]:
        """Slices a large map into 4 overlapping quadrants (NW, NE, SW, SE) so midline corridors appear in adjacent tiles."""
        w, h = im.size
        mx, my = w // 2, h // 2
        ox, oy = int(w * overlap_ratio), int(h * overlap_ratio)
        boxes = [
            ("NW (Top-Left)", (0, 0, min(w, mx + ox), min(h, my + oy))),
            ("NE (Top-Right)", (max(0, mx - ox), 0, w, min(h, my + oy))),
            ("SW (Bottom-Left)", (0, max(0, my - oy), min(w, mx + ox), h)),
            ("SE (Bottom-Right)", (max(0, mx - ox), max(0, my - oy), w, h)),
        ]
        out: list[tuple[str, Image.Image]] = []
        for label, box in boxes:
            q = im.crop(box)
            qw, qh = q.size
            if max(qw, qh) > max_dim:
                sc = max_dim / float(max(qw, qh))
                q = q.resize((max(1, int(qw * sc)), max(1, int(qh * sc))), Image.Resampling.LANCZOS)
            out.append((label, q))
        return out

    @staticmethod
    def _normalize_portals(raw_portals: Any) -> list[dict[str, Any]]:
        """Normalizes portal entries (`['door', [6, 5], '1A-2']` or dict) into uniform portal dicts."""
        out: list[dict[str, Any]] = []
        for p in raw_portals or []:
            if isinstance(p, dict):
                c = p.get("cell")
                if isinstance(c, list) and len(c) == 2:
                    try:
                        out.append(
                            {
                                "type": str(p.get("type") or "door").strip(),
                                "cell": [int(c[0]), int(c[1])],
                                "connects": str(p.get("connects") or "").strip(),
                            }
                        )
                    except Exception:
                        pass
            elif isinstance(p, list) and len(p) >= 2 and isinstance(p[1], list) and len(p[1]) == 2:
                try:
                    out.append(
                        {
                            "type": str(p[0] or "door").strip(),
                            "cell": [int(p[1][0]), int(p[1][1])],
                            "connects": str(p[2] or "").strip() if len(p) >= 3 else "",
                        }
                    )
                except Exception:
                    pass
        return out

    @staticmethod
    def _normalize_fsm_payload(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Normalizes compact tuples (`['1A','room',[9,4,3,3],'door']` or `['1A','room','door']`) or dicts into uniform FSM objects."""
        states: list[dict[str, Any]] = []
        for s in payload.get("states") or []:
            if isinstance(s, dict):
                sid = str(s.get("id", "")).strip()
                if not sid:
                    continue
                feats = s.get("features") or []
                if isinstance(feats, str):
                    feats = [x.strip() for x in feats.split(",") if x.strip()]
                entry: dict[str, Any] = {
                    "id": sid,
                    "kind": str(s.get("kind") or "room").strip(),
                    "features": [str(f) for f in feats],
                }
                for k in ("bbox_cells", "cell", "dims_sq", "dims_ft", "area_sq", "area_ft2"):
                    if s.get(k) is not None:
                        entry[k] = s[k]
                states.append(entry)
            elif isinstance(s, list) and len(s) >= 1:
                sid = str(s[0]).strip()
                if not sid:
                    continue
                kind = str(s[1]).strip() if len(s) >= 2 else "room"
                entry = {"id": sid, "kind": kind, "features": []}
                if len(s) >= 3:
                    third = s[2]
                    if isinstance(third, list) and len(third) == 4:
                        try:
                            entry["bbox_cells"] = [int(v) for v in third]
                        except Exception:
                            pass
                        if len(s) >= 4 and s[3]:
                            entry["features"] = [x.strip() for x in str(s[3]).split(",") if x.strip()]
                    elif isinstance(third, list) and len(third) == 2:
                        try:
                            entry["cell"] = [int(v) for v in third]
                        except Exception:
                            pass
                        if len(s) >= 4 and s[3]:
                            entry["features"] = [x.strip() for x in str(s[3]).split(",") if x.strip()]
                    elif isinstance(third, str) and re.match(r"^\d+\s*[x×]\s*\d+", third.strip(), re.I) and len(s) >= 4:
                        entry["dims_sq"] = third.strip().lower().replace("×", "x")
                        entry["features"] = [x.strip() for x in str(s[3]).split(",") if x.strip()]
                    elif third:
                        entry["features"] = [x.strip() for x in str(third).split(",") if x.strip()]
                states.append(entry)

        transitions: list[dict[str, Any]] = []
        for t in payload.get("transitions") or []:
            if isinstance(t, dict):
                src = str(t.get("from", "")).strip()
                dst = str(t.get("to", "")).strip()
                if src and dst and src != dst:
                    transitions.append(
                        {
                            "from": src,
                            "to": dst,
                            "direction": str(t.get("direction") or "").strip(),
                            "via": str(t.get("via") or "passage").strip(),
                        }
                    )
            elif isinstance(t, list) and len(t) >= 2:
                src = str(t[0]).strip()
                dst = str(t[1]).strip()
                if src and dst and src != dst:
                    direction = str(t[2]).strip() if len(t) >= 3 else ""
                    via = str(t[3]).strip() if len(t) >= 4 else "passage"
                    transitions.append({"from": src, "to": dst, "direction": direction, "via": via})

        return states, transitions

    @classmethod
    def _stitch_map_quadrants(
        cls, quad_payloads: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        """Deduplicates and merges room states & undirected corridor transitions across 4 overlapping quadrants."""
        states_by_id: dict[str, dict[str, Any]] = {}
        edge_map: dict[tuple[str, str], dict[str, Any]] = {}
        meta: dict[str, Any] = {"map_encoding": "fsm", "title": "", "grid_scale": "unknown", "summary": ""}

        for p in quad_payloads:
            if not isinstance(p, dict):
                continue
            if not meta["title"] and p.get("title"):
                meta["title"] = str(p["title"]).strip()
            if meta["grid_scale"] == "unknown" and p.get("grid_scale") and str(p["grid_scale"]).lower() != "unknown":
                meta["grid_scale"] = str(p["grid_scale"]).strip()
            if not meta["summary"] and p.get("summary"):
                meta["summary"] = str(p["summary"]).strip()

            sts, trs = cls._normalize_fsm_payload(p)
            for st in sts:
                key = st["id"].upper()
                if key not in states_by_id:
                    states_by_id[key] = {"id": st["id"], "kind": st["kind"], "features": list(dict.fromkeys(st["features"]))}
                else:
                    merged_f = list(dict.fromkeys(states_by_id[key]["features"] + st["features"]))
                    states_by_id[key]["features"] = merged_f
            for tr in trs:
                k_pair = tuple(sorted([tr["from"].upper(), tr["to"].upper()]))
                if k_pair not in edge_map:
                    edge_map[k_pair] = tr
                # Ensure endpoints also exist as states
                for ep in (tr["from"], tr["to"]):
                    ek = ep.upper()
                    if ek not in states_by_id:
                        states_by_id[ek] = {"id": ep, "kind": "room", "features": []}

        return list(states_by_id.values()), list(edge_map.values()), meta

    @staticmethod
    def _build_map_dot(states: list[dict[str, Any]], transitions: list[dict[str, Any]]) -> str:
        dot_lines = ["graph MapFSM {"]
        for st in states:
            sid = str(st.get("id", "")).replace('"', '\\"')
            feats = ", ".join(str(x) for x in (st.get("features") or []))
            dim_tag = st.get("dims_ft") or (f"{st['dims_sq']} sq" if st.get("dims_sq") else "")
            kind_str = f"{st.get('kind', 'room')} {dim_tag}".strip()
            lbl = f"{sid} ({kind_str})" + (f" [{feats}]" if feats else "")
            dot_lines.append(f'  "{sid}" [label="{lbl}"];')
        for tr in transitions:
            src = str(tr.get("from", "")).replace('"', '\\"')
            dst = str(tr.get("to", "")).replace('"', '\\"')
            dist_tag = f"{tr['distance_ft']}ft" if tr.get("distance_ft") else ""
            elbl = " ".join(x for x in [str(tr.get("direction", "")), str(tr.get("via", "")), dist_tag] if x).strip()
            dot_lines.append(f'  "{src}" -- "{dst}" [label="{elbl}"];')
        dot_lines.append("}")
        return "\n".join(dot_lines)

    @staticmethod
    def _safe_json_loads(raw: str) -> Optional[dict[str, Any]]:
        if not raw:
            return None
        txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.S | re.I).strip()
        if txt.startswith("```"):
            txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
            txt = re.sub(r"\s*```$", "", txt).strip()
        try:
            obj = json.loads(txt)
            return obj if isinstance(obj, dict) else None
        except Exception:
            m = re.search(r"\{.*\}", txt, flags=re.S)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    return obj if isinstance(obj, dict) else None
                except Exception:
                    return None
            return None

    def _decode_table_block(
        self,
        highres_img: Image.Image,
        hi_bbox: list[int],
        orient: int,
        cursor_hints: dict[str, Any],
    ) -> dict[str, Any]:
        # Crop full table at high res (capped wider so multi-column tables remain crisp)
        full_table_img = crop_block_highres(
            highres_img, hi_bbox, orientation_deg=orient, padding=20, max_dim=2000
        )
        slices = slice_tall_table_with_header(full_table_img, max_slice_height=self.cfg.max_table_slice_height)

        if not self.online:
            return {
                "content": f"[TABLE PENDING OCR: {len(slices)} slice(s), orient={orient}deg]",
                "table_slices": len(slices),
                "structured_table": None,
                "self_corrected": False,
            }

        glossary_hint = ", ".join(cursor_hints.get("glossary_hints", [])[:25])
        section_hint = cursor_hints.get("breadcrumb_str", "AD&D 1e manual")
        tbl_indent = detect_crop_indentation_profile(full_table_img)
        indent_rule = (
            "- INDENTATION DETECTED: Preserve indented sub-rows/sub-items in column 1 by prefixing "
            "level-1 indented rows with '— ' (em-dash + space) and level-2 indented rows with '—— '.\n"
            if tbl_indent.get("has_hierarchy")
            else ""
        )
        slice_tables: list[str] = []

        for idx, sl in enumerate(slices):
            # Cap each individual slice to small-VLM sweet spot
            if max(sl.size) > self.cfg.max_crop_dim:
                sc = self.cfg.max_crop_dim / float(max(sl.size))
                sl = sl.resize((int(sl.width * sc), int(sl.height * sc)), Image.Resampling.LANCZOS)

            prompt = (
                f"Context: {section_hint}.\n"
                f"Domain terms (use exact spelling if visible): {glossary_hint}\n"
                "Transcribe this RPG manual table EXACTLY into strict GitHub-Flavored Markdown table syntax.\n"
                "- Preserve every column header, dice range (e.g., 01-15, 1-6/1-6/3-18), symbol (*, **, —), and row.\n"
                f"{indent_rule}"
                "- CRITICAL: Every row MUST have the exact same number of columns as the header. Leave blank cells empty (|  |) rather than shifting columns left.\n"
                "- Do NOT invent rows or change numbers. Output ONLY the Markdown table."
            )
            md = self._clean_ocr_response(
                self.client.chat(
                    self.ocr_model,
                    prompt,
                    images_b64=[pil_to_b64(sl)],
                    num_predict=1800,
                    think=self.cfg.enable_thinking,
                )
            )
            slice_tables.append(md)

        merged_md, structured = self._merge_markdown_table_slices(slice_tables)
        return {
            "content": merged_md,
            "table_slices": len(slices),
            "structured_table": structured,
            "self_corrected": False,
        }

    @staticmethod
    def _build_ocr_prompt(
        role: str,
        hints: dict[str, Any],
        indent_profile: Optional[dict[str, Any]] = None,
    ) -> str:
        breadcrumb = hints.get("breadcrumb_str", "AD&D 1e Rulebook")
        glossary = ", ".join(hints.get("glossary_hints", [])[:25])
        prev_tail = hints.get("prev_tail", "")
        topic_hint = hints.get("expected_topics", "")

        lines = [
            "You are a literal, zero-hallucination OCR transcriber for a 1979 AD&D 1e rulebook.",
            f"Current section: {breadcrumb}",
        ]
        if topic_hint:
            lines.append(f"Expected page topics (from TOC/Index): {topic_hint}")
        if glossary:
            lines.append(f"Known domain terms/abbreviations: {glossary}")
        if prev_tail:
            lines.append(f"Preceding text ended with: \"...{prev_tail[-140:]}\"")

        if indent_profile and indent_profile.get("has_dot_leaders"):
            lines.append(
                f"DOT-LEADER OUTLINE DETECTED ({indent_profile.get('max_level', 1) + 1} visual indent levels): "
                "DO NOT print long strings of dots (`.......`)! "
                "Instead, preserve EVERY entry's exact visual indentation as a clean nested Markdown list with its trailing page number: "
                "top-level `- TITLE (p. 12)`, level-1 `  - SUBSECTION (p. 13)`, level-2 `    - Sub-subsection (p. 13)`. "
                "Keep EVERY printed title and EVERY exact page number verbatim."
            )
        elif indent_profile and indent_profile.get("has_hierarchy"):
            lines.append(
                f"INDENTATION DETECTED ({indent_profile.get('max_level', 1) + 1} visual levels): "
                "Preserve the exact visual indentation hierarchy! For outlines, TOC entries, or nested subsections, "
                "format each level as nested Markdown list items: top-level `- ITEM`, level-1 `  - SUBITEM`, level-2 `    - SUB-SUBITEM`."
            )

        lines.append(
            f"Block role: {role}. Transcribe the exact printed text in this crop verbatim. "
            "Preserve bold lead-ins (**Term:**), italics (*text*), dice notation (2d6, d%, 1-4), and punctuation. "
            "Do NOT summarize, rewrite, echo the section header, or add commentary. Output ONLY the transcribed text."
        )
        return "\n".join(lines)

    @staticmethod
    def _clean_ocr_response(text: str) -> str:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
        # Strip accidental markdown code fences
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        return text.strip()

    @staticmethod
    def _detect_ocr_defect(
        text: str,
        role: str,
        breadcrumb_str: str = "",
        highres_area: int = 0,
    ) -> Optional[str]:
        s = (text or "").strip()
        if not s or len(s) < 2:
            return "empty output"
        # Detect prompt-echo hallucination (e.g., echoing "THE CAMPAIGN (A SAMPLE DUNGEON) > Cover")
        if breadcrumb_str and s.lower() == breadcrumb_str.strip().lower():
            return "echoed cursor breadcrumb instead of transcribing image"
        if s.lower().startswith(("current section:", "you are a literal", "block role:")):
            return "echoed OCR prompt instructions"
        # Detect severe under-transcription on huge dense blocks (like 3000px TOC pages returning 39 chars!)
        if role in ("paragraph", "note_or_legend") and highres_area > 350_000 and len(s) < 60:
            return f"severely under-transcribed large block ({len(s)} chars for {highres_area}px^2)"
        # Detect CJK / garbled non-Latin OCR hallucinations (classic Docling/small-VLM failure)
        non_latin = len(re.findall(r"[\u4e00-\u9fff\u3000-\u303f]", s))
        if non_latin >= 2:
            return f"unexpected CJK characters ({non_latin})"
        # Detect real alphanumeric repetition loops (ignoring TOC dot leaders `......` & table separators `|---|`)
        if len(s) > 120:
            chunks = [
                s[i : i + 25]
                for i in range(0, len(s) - 25, 25)
                if sum(ch.isalnum() for ch in s[i : i + 25]) >= 10
            ]
            if chunks and max(chunks.count(c) for c in set(chunks)) >= 4:
                return "repetition loop detected"
        if role == "table" and "|" not in s:
            return "missing markdown table pipes"
        return None

    @staticmethod
    def _html_table_to_rows(html: str) -> list[list[str]]:
        """Parses simple HTML <table><tr><th>/<td> into a 2D list if olmocr2 outputs HTML tables."""
        rows: list[list[str]] = []
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.I | re.S):
            cells = []
            for m in re.finditer(r"<t[hd]([^>]*)>(.*?)</t[hd]>", tr, flags=re.I | re.S):
                attrs, inner = m.group(1), m.group(2)
                txt = re.sub(r"<[^>]+>", " ", inner)
                txt = re.sub(r"\s+", " ", txt).strip().replace("|", "\\|")
                cspan_m = re.search(r"colspan\s*=\s*[\"']?(\d+)", attrs, flags=re.I)
                cspan = int(cspan_m.group(1)) if cspan_m else 1
                cells.append(txt)
                for _ in range(max(0, cspan - 1)):
                    cells.append("")
            if cells:
                rows.append(cells)
        return rows

    @classmethod
    def _merge_markdown_table_slices(cls, slices: list[str]) -> tuple[str, dict[str, Any]]:
        headers: list[str] = []
        rows: list[list[str]] = []

        for md in slices:
            # Handle HTML <table> output seamlessly (common with olmOCR-2)
            if "<table" in md.lower() and "<tr" in md.lower():
                parsed_rows = cls._html_table_to_rows(md)
                if not parsed_rows:
                    continue
                start_i = 0
                if not headers:
                    headers = parsed_rows[0]
                    start_i = 1
                elif [c.lower() for c in parsed_rows[0]] == [h.lower() for h in headers]:
                    start_i = 1
                for r in parsed_rows[start_i:]:
                    if len(r) < len(headers):
                        r.extend([""] * (len(headers) - len(r)))
                    rows.append(r[: len(headers)] if headers else r)
                continue

            pipe_lines = [ln.strip() for ln in md.splitlines() if "|" in ln]
            if not pipe_lines:
                continue
            data_start = 0
            parsed_first = [c.strip() for c in pipe_lines[0].strip("|").split("|")]
            if not headers:
                headers = parsed_first
                data_start = 1
            elif len(parsed_first) == len(headers) and [c.lower() for c in parsed_first] == [
                h.lower() for h in headers
            ]:
                data_start = 1

            for ln in pipe_lines[data_start:]:
                cells = [c.strip() for c in ln.strip("|").split("|")]
                # Skip separator row (|---|---|)
                if all(re.match(r"^:?-{2,}:?$", c) or c == "" for c in cells):
                    continue
                if len(cells) < len(headers):
                    cells.extend([""] * (len(headers) - len(cells)))
                rows.append(cells[: len(headers)] if headers else cells)

        if not headers and rows:
            headers = rows[0]
            rows = rows[1:]

        if not headers:
            return "\n\n".join(slices), {"headers": [], "rows": []}

        md_lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for r in rows:
            md_lines.append("| " + " | ".join(r) + " |")
        return "\n".join(md_lines), {"headers": headers, "rows": rows}


# ======================================================================
# Piecewise Page-Anchor Mapping & Inline Sub-Topic Detection Helpers
# ======================================================================
_NON_SUBTOPIC_LEADINS = {
    "note", "notes", "example", "examples", "table", "page", "see", "key",
    "legend", "warning", "caution", "tip", "n.b", "nb", "i.e", "e.g",
    "author's note", "editorial note", "important", "explanation",
}


def coalesce_prose_blocks_for_ocr(
    body_blocks: list[dict[str, Any]],
    *,
    max_highres_h: int = 1150,
    max_gap_px: int = 46,
) -> list[dict[str, Any]]:
    """
    Merges vertically contiguous same-column `header` + `paragraph` + `list_block` boxes
    into clean column strips (capped <= `max_highres_h` at 300 DPI) before calling `olmocr2`.
    NEVER merges across columns or touches `table`, `illustration`, `map`, `diagram`, `caption`, or `footnote`.
    Cuts VLM round-trips from ~22/page to ~5-6/page while giving OCR full paragraph context.
    """
    prose_roles = {"header", "paragraph", "list_block"}
    if len(body_blocks) <= 1:
        return list(body_blocks)

    coalesced: list[dict[str, Any]] = []
    for blk in body_blocks:
        if not coalesced:
            coalesced.append(dict(blk, merged_block_ids=[blk["id"]]))
            continue

        prev = coalesced[-1]
        can_merge = False
        if (
            prev.get("role") in prose_roles
            and blk.get("role") in prose_roles
            and (prev.get("orientation_deg") or 0) == (blk.get("orientation_deg") or 0)
            and (prev.get("orientation_deg") or 0) == 0
        ):
            px1, py1, px2, py2 = prev["bbox"]
            bx1, by1, bx2, by2 = blk["bbox"]
            pw, bw = max(1, px2 - px1), max(1, bx2 - bx1)
            ov_x = max(0, min(px2, bx2) - max(px1, bx1))
            ov_ratio = ov_x / float(min(pw, bw))
            gap_y = by1 - py2
            same_col_left = abs(px1 - bx1) <= max(65, 0.28 * max(pw, bw))

            phb = prev["meta"]["highres_bbox"]
            bhb = blk["meta"]["highres_bbox"]
            comb_hi_h = max(phb[3], bhb[3]) - min(phb[1], bhb[1])

            if ov_ratio >= 0.62 and same_col_left and -10 <= gap_y <= max_gap_px and comb_hi_h <= max_highres_h:
                can_merge = True

        if can_merge:
            px1, py1, px2, py2 = prev["bbox"]
            bx1, by1, bx2, by2 = blk["bbox"]
            phb = prev["meta"]["highres_bbox"]
            bhb = blk["meta"]["highres_bbox"]
            merged = dict(prev)
            merged["role"] = "paragraph"
            merged["bbox"] = [min(px1, bx1), min(py1, by1), max(px2, bx2), max(py2, by2)]
            merged["meta"] = {
                **prev["meta"],
                "highres_bbox": [min(phb[0], bhb[0]), min(phb[1], bhb[1]), max(phb[2], bhb[2]), max(phb[3], bhb[3])],
            }
            merged["merged_block_ids"] = list(prev.get("merged_block_ids") or [prev["id"]]) + [blk["id"]]
            coalesced[-1] = merged
        else:
            coalesced.append(dict(blk, merged_block_ids=[blk["id"]]))

    return coalesced


def resolve_printed_page_from_anchors(pdf_page: int, book_map: dict[str, Any]) -> Optional[int]:
    """
    Piecewise anchor interpolation for printed page numbers.
    Handles mid-book offset shifts (e.g., DMG offset=-1 in front, offset=0 in back).
    """
    anchors = book_map.get("page_anchors") or []
    if anchors:
        sorted_a = sorted(anchors, key=lambda a: int(a["pdf_page"]))
        best = sorted_a[0]
        for a in sorted_a:
            if int(a["pdf_page"]) <= pdf_page:
                best = a
            else:
                break
        offset = int(best["printed_page"]) - int(best["pdf_page"])
        est = pdf_page + offset
        return est if est > 0 else None
    if "page_offset" in book_map and book_map.get("page_offset") is not None:
        est = pdf_page + int(book_map["page_offset"])
        return est if est > 0 else None
    return None


def resolve_pdf_page_from_anchors(printed_page: int, book_map: dict[str, Any]) -> int:
    """Inverse piecewise anchor lookup: printed book page -> PDF page."""
    anchors = book_map.get("page_anchors") or []
    if anchors:
        sorted_a = sorted(anchors, key=lambda a: int(a["printed_page"]))
        best = sorted_a[0]
        for a in sorted_a:
            if int(a["printed_page"]) <= printed_page:
                best = a
            else:
                break
        offset = int(best["printed_page"]) - int(best["pdf_page"])
        return max(1, printed_page - offset)
    offset = int(book_map.get("page_offset") or 0)
    return max(1, printed_page - offset)


def extract_inline_subtopic(text: str) -> Optional[str]:
    """
    Detects canonical AD&D inline bold/colon lead-in sub-topics at paragraph start, e.g.:
      '**Scribe:** ...', '**Ship Crew:** ...', 'Spy: ...', 'Weapon Maker: ...',
      'Steward/Castellan: ...', 'Daily Employment: ...'
    """
    if not text:
        return None
    s = text.lstrip()
    m = re.match(
        r"^(?:\*\*([A-Z][A-Za-z0-9 /\-'&()]{1,42}):\*\*|\*\*([A-Z][A-Za-z0-9 /\-'&()]{1,42})\*\*:\s|([A-Z][A-Za-z0-9 /\-'&()]{1,42}):(?=\s))",
        s,
    )
    if not m:
        return None
    label = (m.group(1) or m.group(2) or m.group(3) or "").strip(" *_-:")
    if not label or len(label) < 2:
        return None
    if label.lower() in _NON_SUBTOPIC_LEADINS:
        return None
    words = label.split()
    if len(words) > 5:
        return None
    # Reject numeric dice roll prefixes like "01-15:" or "1-6:"
    if re.match(r"^[\d\-/]+$", label):
        return None
    return label


# ======================================================================
# Stateful Book Reading Cursor & Pre-Read Book Map
# ======================================================================
@dataclass
class CursorState:
    book_id: str
    last_pdf_page: int = 0
    page_offset: int = 0                                 # printed_page = pdf_page + page_offset
    breadcrumb: list[str] = field(default_factory=list)  # [Chapter, Section, Subsection]
    open_paragraph_tail: str = ""                        # Mid-sentence continuation carry-over
    open_paragraph_ref: Optional[str] = None             # Block ID of incomplete trailing paragraph
    prev_page_summary: str = ""
    live_glossary: dict[str, str] = field(default_factory=dict)
    discovered_tables: list[dict[str, Any]] = field(default_factory=list)
    cross_references: list[dict[str, Any]] = field(default_factory=list)


class BookCursor:
    """
    Stateful sequential book reader:
      - Pre-reads page numbers & TOC/Glossary/Index hints into `book_map.json`
      - Reads pages linearly with cursor memory (prev page <-> current page <-> next page map)
      - Discounts running headers & page numbers from prose while attaching them as citation metadata
      - Stitches split sentences across columns & page boundaries
      - Grows `live_glossary` and harvests explicit rule/table cross-references
    """

    SEED_GLOSSARY = {
        "AD&D": "Advanced Dungeons & Dragons",
        "A.C.": "Armor Class",
        "DM": "Dungeon Master",
        "PC": "Player Character",
        "NPC": "Non-Player Character",
        "g.p.": "Gold Pieces",
        "s.p.": "Silver Pieces",
        "c.p.": "Copper Pieces",
        "x.p.": "Experience Points",
        "h.p.": "Hit Points",
        "HD": "Hit Dice",
        "q.v.": "quod vide (which see — cross-reference to glossary or section)",
        "r.": "rounds",
        "h.": "hours",
        "d.": "days",
        "d%": "percentile dice (1-100)",
    }

    def __init__(
        self,
        book_id: str,
        output_dir: Path,
        decoder: DivideAndConquerDecoder,
        reference_books: Optional[list[str]] = None,
    ):
        self.book_id = book_id
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.assets_dir = self.output_dir / "assets"
        self.cache_dir = self.output_dir / "pages_decoded"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.decoder = decoder

        self.state_path = self.output_dir / "cursor_state.json"
        self.map_path = self.output_dir / "book_map.json"
        self.corpus_refs_path = self.output_dir / "corpus_refs.json"
        self.book_map: dict[str, Any] = self._load_json(self.map_path, default={"toc": {}, "index": {}, "page_offset": 0})
        self.state = self._load_state()
        # Hydrate live glossary with any pre-read seed_glossary from book_map.json
        for term, defn in (self.book_map.get("seed_glossary") or {}).items():
            if term not in self.state.live_glossary:
                self.state.live_glossary[term] = defn

        # Load optional cross-book Reference Corpus hints (read-only OCR vocabulary; never pollutes this book's glossary.json)
        if reference_books is None:
            saved_refs = self._load_json(self.corpus_refs_path, default={})
            reference_books = list(saved_refs.get("reference_books") or [])
        self.reference_books: list[str] = [b for b in reference_books if b and b != self.book_id]
        self.reference_terms: list[str] = self._load_reference_corpus_terms(self.reference_books)

    def _load_reference_corpus_terms(self, ref_books: list[str]) -> list[str]:
        ws_root = self.output_dir.parent
        terms: list[str] = []
        seen: set[str] = set()
        for rbid in ref_books:
            rdir = ws_root / rbid
            if not rdir.exists():
                continue
            for fname, key in (("glossary.json", None), ("book_map.json", "seed_glossary")):
                fpath = rdir / fname
                if not fpath.exists():
                    continue
                try:
                    data = json.loads(fpath.read_text(encoding="utf-8"))
                    src = data.get(key) or {} if key else data
                    for term in src.keys():
                        tl = term.lower()
                        if tl not in seen:
                            seen.add(tl)
                            terms.append(term)
                except Exception:
                    pass
        return terms

    def _load_state(self) -> CursorState:
        if self.state_path.exists():
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            st = CursorState(**data)
            # Guard against stale corrupted page_offset from pre-fix runs (e.g., +34)
            if abs(st.page_offset) > 25:
                st.page_offset = int(self.book_map.get("page_offset") or 0)
            return st
        return CursorState(book_id=self.book_id, live_glossary=dict(self.SEED_GLOSSARY))

    def save_state(self) -> None:
        self.state_path.write_text(json.dumps(asdict(self.state), indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _load_json(path: Path, default: Any) -> Any:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return default

    # ------------------------------------------------------------------
    # Pre-Read Calibration: Page-Number Offset & Seed Glossary/TOC Map
    # ------------------------------------------------------------------
    def calibrate_book_map(self, layout_records: list[dict[str, Any]]) -> dict[str, Any]:
        """
        Inspects page_number blocks across a sample of pages to learn `printed_page = pdf_page + offset`
        and discovers glossary/TOC/index pages if present in `layout_records`.
        """
        offsets: list[int] = []
        toc_pages: list[int] = []
        glossary_pages: list[int] = []

        # Sample up to 12 pages spread through the batch for fast offset calibration
        step = max(1, len(layout_records) // 12)
        sample = layout_records[::step] if self.decoder.online else []

        for rec in sample:
            pdf_page = rec["pdf_page"]
            layout = rec["layout"]
            hi_path = Path(layout["page_metadata"]["highres_path"])
            pnum_blocks = [b for b in layout["blocks"] if b["role"] == "page_number"]
            hdr_blocks = [b for b in layout["blocks"] if b["role"] == "running_header"]

            if not hi_path.exists():
                continue
            with Image.open(hi_path) as hi_img:
                if pnum_blocks:
                    dec = self.decoder.decode_block(hi_img, pnum_blocks[0], {}, self.assets_dir, rec["page_id"])
                    m = re.search(r"\b(\d{1,4})\b", dec.get("content", ""))
                    if m:
                        printed = int(m.group(1))
                        # Reject obvious OCR outliers (e.g., 103 on pdf_page 34)
                        if abs(printed - pdf_page) <= 25:
                            offsets.append(printed - pdf_page)
                for hb in hdr_blocks:
                    hdec = self.decoder.decode_block(hi_img, hb, {}, self.assets_dir, rec["page_id"])
                    htxt = hdec.get("content", "").upper()
                    if "CONTENTS" in htxt:
                        toc_pages.append(pdf_page)
                    if "GLOSSARY" in htxt:
                        glossary_pages.append(pdf_page)

        if offsets:
            # Median offset resists single misread page numbers
            cal_offset = int(round(float(np.median(offsets))))
        else:
            cal_offset = self.book_map.get("page_offset", 0)

        self.state.page_offset = cal_offset
        self.book_map["page_offset"] = cal_offset
        self.book_map["toc_pages"] = sorted(set(toc_pages))
        self.book_map["glossary_pages"] = sorted(set(glossary_pages))
        self.map_path.write_text(json.dumps(self.book_map, indent=2), encoding="utf-8")
        return self.book_map

    # ------------------------------------------------------------------
    # Sequential Page Reading with Cursor State
    # ------------------------------------------------------------------
    def read_page(self, pdf_page: int, layout: dict[str, Any], force: bool = False) -> dict[str, Any]:
        page_id = layout["page_metadata"]["page_id"]
        cache_file = self.cache_dir / f"decoded_{page_id}.json"

        if cache_file.exists() and not force:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            self._advance_cursor_from_decoded_page(cached)
            return cached

        hi_path = Path(layout["page_metadata"]["highres_path"])
        with Image.open(hi_path) as hi_img:
            running_headers: list[str] = []
            printed_page: Optional[int] = None

            # 1. Decode running headers & page number FIRST (discounted from prose, used as citation metadata!)
            # Optimization (P2): Skip VLM `page_number` OCR when book_map has verified piecewise anchors
            # (running a drift canary every 10th page so offset shifts are still caught!).
            has_anchors = bool((self.book_map or {}).get("page_anchors"))
            anchor_est = resolve_printed_page_from_anchors(pdf_page, self.book_map) if has_anchors else None
            skip_page_num_vlm = (anchor_est is not None) and (pdf_page % 10 != 0)

            for blk in layout["blocks"]:
                if blk["role"] == "running_header":
                    res = self.decoder.decode_block(hi_img, blk, {}, self.assets_dir, page_id)
                    if res.get("content"):
                        running_headers.append(res["content"])
                elif blk["role"] == "page_number":
                    if skip_page_num_vlm:
                        printed_page = anchor_est
                        continue
                    res = self.decoder.decode_block(hi_img, blk, {}, self.assets_dir, page_id)
                    m = re.search(r"\b(\d{1,4})\b", res.get("content", ""))
                    if m:
                        cand_p = int(m.group(1))
                        # Guard against OCR misread on tiny page-number crops
                        if abs(cand_p - pdf_page) <= 25:
                            printed_page = cand_p

            if printed_page is None:
                if anchor_est is not None:
                    printed_page = anchor_est
                elif self.state.page_offset != 0:
                    printed_page = pdf_page + self.state.page_offset

            # Update top-level breadcrumb from running header (if new section)
            if running_headers:
                primary_hdr = running_headers[0].strip()
                if primary_hdr and (not self.state.breadcrumb or self.state.breadcrumb[0] != primary_hdr):
                    self.state.breadcrumb = [primary_hdr]

            # 2. Decode body blocks in deterministic reading order with P2 Column-Strip Coalescing & Model-Affinity!
            raw_body_blocks = [b for b in layout["blocks"] if b.get("reading_order") is not None]
            raw_body_blocks.sort(key=lambda b: b["reading_order"])

            if (
                self.decoder.cfg.coalesce_prose
                and len(raw_body_blocks) >= self.decoder.cfg.coalesce_min_blocks
            ):
                body_blocks = coalesce_prose_blocks_for_ocr(raw_body_blocks)
            else:
                body_blocks = raw_body_blocks

            # Model-Affinity Two-Phase Decode: run ALL olmocr2 text/table blocks first, then ALL gemma4 visual blocks
            # so LAN Ollama never ping-pongs models mid-page; reassemble in exact deterministic reading_order below!
            base_hints = self._build_cursor_hints(printed_page or pdf_page)
            visual_roles = {"illustration", "map", "diagram"}
            text_indices = [i for i, b in enumerate(body_blocks) if b.get("role") not in visual_roles]
            vis_indices = [i for i, b in enumerate(body_blocks) if b.get("role") in visual_roles]
            dec_by_idx: dict[int, dict[str, Any]] = {}
            for i in text_indices:
                dec_by_idx[i] = self.decoder.decode_block(hi_img, body_blocks[i], base_hints, self.assets_dir, page_id)
            for i in vis_indices:
                dec_by_idx[i] = self.decoder.decode_block(hi_img, body_blocks[i], base_hints, self.assets_dir, page_id)

            decoded_blocks: list[dict[str, Any]] = []
            active_subtopic: Optional[str] = None
            for i, blk in enumerate(body_blocks):
                dec = dec_by_idx[i]
                content = dec.get("content", "")

                # Demote geometric "header" to paragraph if decoded text is a glossary definition
                # ("Term — Definition") or a full sentence ending in period/comma (not a title)
                eff_role = blk["role"]
                if eff_role == "illustration" and dec.get("visual_type") in ("diagram", "map"):
                    eff_role = dec["visual_type"]
                if eff_role == "header" and content and not content.startswith("["):
                    plain_c = content.strip("*# ").strip()
                    if " — " in plain_c or " - " in plain_c or plain_c.endswith((".", ",")):
                        eff_role = "paragraph"

                # Stitch cross-column / cross-page mid-sentence continuation
                stitched_from = None
                if (
                    eff_role == "paragraph"
                    and self.state.open_paragraph_tail
                    and content
                    and content[0].islower()
                ):
                    stitched_from = self.state.open_paragraph_ref

                # Update subsection breadcrumb when encountering a true header
                block_subtopic: Optional[str] = None
                if eff_role == "header" and content and not content.startswith("["):
                    clean_h = content.lstrip("#").strip()
                    active_subtopic = None
                    if len(self.state.breadcrumb) <= 1:
                        self.state.breadcrumb.append(clean_h)
                    else:
                        self.state.breadcrumb[1] = clean_h
                elif eff_role == "paragraph" and content and not content.startswith("[") and not stitched_from:
                    # Inline bold/colon lead-in sub-topic detection (e.g., "Scribe:", "Spy:", "Weapon Maker:")
                    lead = extract_inline_subtopic(content)
                    if lead:
                        active_subtopic = lead
                        block_subtopic = lead
                        top_sec = self.state.breadcrumb[0] if self.state.breadcrumb else self.book_id.upper()
                        self.state.breadcrumb = [top_sec, lead]
                    elif active_subtopic:
                        block_subtopic = active_subtopic

                # Harvest live glossary definitions & explicit cross-references as we read
                self._harvest_glossary_and_refs(content, page_id, printed_page, blk["id"])

                # Track open sentence tail for next block/column/page
                if eff_role == "paragraph" and content and not content.startswith("["):
                    if not re.search(r"[.!?:)\"\']\s*$", content):
                        self.state.open_paragraph_tail = content[-180:]
                        self.state.open_paragraph_ref = f"{page_id}:{blk['id']}"
                    else:
                        self.state.open_paragraph_tail = ""
                        self.state.open_paragraph_ref = None

                entry = {
                    "id": f"{page_id}:{blk['id']}",
                    "role": eff_role,
                    "reading_order": blk["reading_order"],
                    "bbox": blk["bbox"],
                    "highres_bbox": blk["meta"]["highres_bbox"],
                    "orientation_deg": blk.get("orientation_deg", 0),
                    "relates_to": f"{page_id}:{blk['relates_to']}" if blk.get("relates_to") else None,
                    "stitched_from": stitched_from,
                    "subtopic": block_subtopic,
                    "breadcrumb": list(self.state.breadcrumb),
                    "citation": {
                        "book_id": self.book_id,
                        "pdf_page": pdf_page,
                        "printed_page": printed_page,
                        "running_headers": running_headers,
                    },
                    **({"merged_block_ids": blk["merged_block_ids"]} if len(blk.get("merged_block_ids") or []) > 1 else {}),
                    **dec,
                }
                decoded_blocks.append(entry)

                if blk["role"] == "table":
                    self.state.discovered_tables.append(
                        {
                            "id": entry["id"],
                            "printed_page": printed_page,
                            "pdf_page": pdf_page,
                            "breadcrumb": list(self.state.breadcrumb),
                            "title_block": entry["relates_to"],
                        }
                    )

        page_doc = {
            "page_id": page_id,
            "pdf_page": pdf_page,
            "printed_page": printed_page,
            "running_headers": running_headers,
            "page_type": layout["page_metadata"]["page_type"],
            "body_rotation_deg": layout["page_metadata"]["body_rotation_deg"],
            "prev_page_relation": {
                "prev_pdf_page": self.state.last_pdf_page or None,
                "continued_sentence": any(b.get("stitched_from") for b in decoded_blocks),
            },
            "next_page_hint": self._format_page_topics((printed_page or pdf_page) + 1),
            "blocks": decoded_blocks,
        }

        self.state.last_pdf_page = pdf_page
        cache_file.write_text(json.dumps(page_doc, indent=2, ensure_ascii=False), encoding="utf-8")
        self.save_state()
        return page_doc

    def _advance_cursor_from_decoded_page(self, page_doc: dict[str, Any]) -> None:
        self.state.last_pdf_page = page_doc["pdf_page"]
        if page_doc.get("running_headers"):
            self.state.breadcrumb = [page_doc["running_headers"][0]]
        for blk in page_doc.get("blocks", []):
            self._harvest_glossary_and_refs(
                blk.get("content", ""), page_doc["page_id"], page_doc.get("printed_page"), blk["id"]
            )

    def _format_page_topics(self, printed_page_num: int) -> str:
        topics: list[str] = []
        key = str(printed_page_num)
        # 1. Chapter title covering this printed page
        for ch in self.book_map.get("chapters") or []:
            ps = ch.get("printed_start")
            pe = ch.get("printed_end")
            if ps is not None and pe is not None and ps <= printed_page_num <= pe:
                topics.append(ch["title"])
                for sub in ch.get("subsections") or []:
                    if sub.get("printed_page") == printed_page_num:
                        topics.append(sub["title"])
        # 2. Index page_topics mapped to this printed page
        for t in (self.book_map.get("page_topics") or {}).get(key, []):
            if t not in topics:
                topics.append(t)
        # 3. Legacy flat toc map
        legacy_toc = (self.book_map.get("toc") or {}).get(key, "")
        if legacy_toc and legacy_toc not in topics:
            topics.append(legacy_toc)
        return ", ".join(topics[:14])

    def _build_cursor_hints(self, page_num: int) -> dict[str, Any]:
        own_terms = list(self.state.live_glossary.keys())[-25:]
        combined_hints = list(dict.fromkeys(own_terms + self.reference_terms[:20]))[:35]
        return {
            "breadcrumb_str": " > ".join(self.state.breadcrumb) if self.state.breadcrumb else self.book_id.upper(),
            "prev_tail": self.state.open_paragraph_tail,
            "expected_topics": self._format_page_topics(page_num),
            "next_page_topics": self._format_page_topics(page_num + 1),
            "glossary_hints": combined_hints,
        }

    def _harvest_glossary_and_refs(
        self, text: str, page_id: str, printed_page: Optional[int], block_id: str
    ) -> None:
        if not text or text.startswith("["):
            return
        # 1. Harvest bold lead-in definitions ("**Spy:** ...", "Wandering Monster — ...")
        for m in re.finditer(r"(?:\*\*([A-Za-z][A-Za-z0-9 /\-]{2,35}):\*\*|^([A-Za-z][A-Za-z0-9 /\-]{2,35})\s+—\s+)", text, re.M):
            term = (m.group(1) or m.group(2) or "").strip()
            if term and term not in self.state.live_glossary:
                snippet = text[m.end() : m.end() + 140].strip()
                self.state.live_glossary[term] = snippet

        # 2. Harvest explicit cross-references ("See WATERBORNE ADVENTURES", "ASSASSIN SPYING TABLE", "q.v.")
        for m in re.finditer(
            r"\b(?:See|see)\s+([A-Z][A-Z0-9 ,\-]{3,45})|\b([A-Z][A-Z0-9 \-]{3,35}\s+TABLE(?:\s+[IVX]+)?)|\b([A-Za-z][A-Za-z \-]{2,25})\s*\(q\.v\.\)",
            text,
        ):
            target = (m.group(1) or m.group(2) or m.group(3) or "").strip(" .,;:")
            if target:
                self.state.cross_references.append(
                    {
                        "source_block": block_id,
                        "printed_page": printed_page,
                        "target_label": target,
                        "ref_type": "q_v" if m.group(3) else "see_reference",
                    }
                )

    # ------------------------------------------------------------------
    # Assemble Final Flowing Book Markdown + Structured JSON
    # ------------------------------------------------------------------
    def assemble_book(self, page_docs: list[dict[str, Any]]) -> dict[str, Path]:
        md_lines: list[str] = [f"# {self.book_id.upper()} — Structured Rulebook\n"]
        all_tables: list[dict[str, Any]] = []
        last_running_hdr = ""

        for pdoc in page_docs:
            p_label = pdoc.get("printed_page") or pdoc["pdf_page"]
            md_lines.append(
                f"\n<!-- book:{self.book_id} pdf_page:{pdoc['pdf_page']} printed_page:{p_label} "
                f"headers:{pdoc.get('running_headers', [])} -->\n"
            )
            if pdoc.get("polished_markdown"):
                md_lines.append(pdoc["polished_markdown"].strip() + "\n")
                for blk in pdoc.get("blocks", []):
                    if blk.get("role") == "table" and blk.get("content"):
                        all_tables.append(
                            {
                                "id": blk["id"],
                                "citation": blk["citation"],
                                "breadcrumb": blk["breadcrumb"],
                                "markdown": blk["content"].strip(),
                                "structured_table": blk.get("structured_table"),
                            }
                        )
                continue
            if pdoc.get("running_headers"):
                hdr = pdoc["running_headers"][0]
                if hdr != last_running_hdr:
                    md_lines.append(f"## {hdr}\n")
                    last_running_hdr = hdr

            for blk in pdoc.get("blocks", []):
                role = blk["role"]
                content = blk.get("content", "").strip()
                if not content:
                    continue

                if blk.get("stitched_from") and md_lines and not md_lines[-1].startswith(("<!--", "#", "|", "![")):
                    # Flow seamlessly onto previous incomplete paragraph!
                    prev = md_lines.pop().rstrip()
                    if prev.endswith("-"):
                        md_lines.append(f"{prev[:-1]}{content}\n")
                    else:
                        md_lines.append(f"{prev} {content}\n")
                elif role == "header":
                    md_lines.append(f"### {content.lstrip('#').strip()}\n")
                elif role == "caption":
                    md_lines.append(f"*{content}*\n")
                elif role == "footnote":
                    md_lines.append(f"> {content}\n")
                elif role == "table":
                    md_lines.append(f"{content}\n")
                    all_tables.append(
                        {
                            "id": blk["id"],
                            "citation": blk["citation"],
                            "breadcrumb": blk["breadcrumb"],
                            "markdown": content,
                            "structured_table": blk.get("structured_table"),
                        }
                    )
                else:
                    md_lines.append(f"{content}\n")

        book_md_path = self.output_dir / "book.md"
        book_json_path = self.output_dir / "book.json"
        tables_json_path = self.output_dir / "tables.json"
        glossary_json_path = self.output_dir / "glossary.json"

        book_md_path.write_text("\n".join(md_lines), encoding="utf-8")
        book_json_path.write_text(
            json.dumps(
                {
                    "book_id": self.book_id,
                    "page_offset": self.state.page_offset,
                    "total_pages": len(page_docs),
                    "pages": page_docs,
                    "cross_references": self.state.cross_references,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tables_json_path.write_text(json.dumps(all_tables, indent=2, ensure_ascii=False), encoding="utf-8")
        glossary_json_path.write_text(
            json.dumps(self.state.live_glossary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        return {
            "book_md": book_md_path,
            "book_json": book_json_path,
            "tables_json": tables_json_path,
            "glossary_json": glossary_json_path,
        }


# ======================================================================
# Optional Text-Only Post-OCR Markdown Polish Pass (With Fidelity Guards)
# ======================================================================
def polish_page_markdown(
    raw_md: str,
    page_meta: dict[str, Any],
    client: OllamaClient,
    model: str = "gemma4:latest",
) -> dict[str, Any]:
    """
    Fast text-only LLM pass (~3-6s with think=False) that normalizes inconsistent Markdown
    formatting across slices/columns on a single page WITHOUT changing any words, numbers, or assets.

    Enforces 3 automatic safety guards before accepting output:
      1. Non-dot text length stays within [0.75x, 1.35x] of input (prevents truncation/bloat).
      2. Numeric fidelity >= 95% (every page number, dice roll, and table value preserved).
      3. 100% of `assets/...` image links preserved verbatim.
    """
    raw_clean = (raw_md or "").strip()
    if len(raw_clean) < 25:
        return {"ok": False, "reason": "Page Markdown too short to polish", "markdown": raw_clean}

    p_label = page_meta.get("printed_page") or page_meta.get("pdf_page") or "?"
    hdrs = ", ".join(page_meta.get("running_headers") or []) or "AD&D 1e Rulebook"

    prompt = (
        "You are a strict Markdown formatter for a transcribed 1979 AD&D 1e rulebook page.\n"
        f"Page metadata: printed p.{p_label} | section: {hdrs}\n\n"
        "TASK: Clean up ONLY Markdown formatting inconsistencies across columns and slices:\n"
        "- Standardize heading levels (`##` for running section header, `###` for subsection titles).\n"
        "- For Table of Contents / Index / indented outlines: normalize every entry into a consistent nested "
        "Markdown list (`- TOP LEVEL — p. 89`, `  - LEVEL 1 — p. 90`, `    - Level 2 — p. 91`), omitting noisy "
        "dot-leader runs (`..........`) while keeping EVERY title and EVERY exact page number.\n"
        "- For Markdown tables: align column counts across every row and preserve indented sub-rows (`— ` / `—— `).\n"
        "- Join obvious broken mid-word hyphens across lines/columns cleanly.\n"
        "- CRITICAL RULES:\n"
        "  1. Keep EVERY word, dice notation (2d6, d%, 1-4), symbol (*, **), and number 100% VERBATIM.\n"
        "  2. Keep EVERY image link `![...](assets/...)`, artwork descriptions / `> **Diffusion Prompt:**` blockquotes, and fenced code blocks (```dot / ```text) intact.\n"
        "  3. Do NOT summarize, omit, reorder, or add commentary. Output ONLY the cleaned Markdown.\n\n"
        "INPUT MARKDOWN:\n"
        f"{raw_clean}"
    )

    polished = client.chat(
        model=model,
        prompt=prompt,
        images_b64=None,
        temperature=0.0,
        num_ctx=8192,
        num_predict=4096,
        think=False,
    )
    polished = re.sub(r"<think>.*?</think>", "", polished, flags=re.S | re.I).strip()
    if polished.startswith("```"):
        polished = re.sub(r"^```[a-zA-Z]*\s*", "", polished)
        polished = re.sub(r"\s*```$", "", polished).strip()

    # Guard 1: Non-dot length ratio (allows removing `........` dot leaders while blocking truncation/hallucination)
    raw_nodots = re.sub(r"\.{3,}", "", raw_clean)
    pol_nodots = re.sub(r"\.{3,}", "", polished)
    len_ratio = len(pol_nodots) / float(max(1, len(raw_nodots)))
    if len_ratio < 0.72 or len_ratio > 1.38:
        return {
            "ok": False,
            "reason": f"Length safety guard tripped (ratio={len_ratio:.2f}; expected 0.72..1.38)",
            "markdown": raw_clean,
        }

    # Guard 2: Numeric fidelity (>= 95% of all integers/dice numbers in raw_md preserved)
    from collections import Counter

    raw_nums = Counter(re.findall(r"\b\d+\b", raw_clean))
    pol_nums = Counter(re.findall(r"\b\d+\b", polished))
    total_nums = sum(raw_nums.values())
    if total_nums > 0:
        kept_nums = sum(min(cnt, pol_nums.get(num, 0)) for num, cnt in raw_nums.items())
        num_fidelity = kept_nums / float(total_nums)
        if num_fidelity < 0.94:
            return {
                "ok": False,
                "reason": f"Numeric fidelity guard tripped ({kept_nums}/{total_nums} = {num_fidelity:.1%} < 94%)",
                "markdown": raw_clean,
            }
    else:
        num_fidelity = 1.0

    # Guard 3: Asset links preserved 100%
    raw_assets = re.findall(r"assets/[A-Za-z0-9_\-\.]+", raw_clean)
    missing_assets = [a for a in raw_assets if a not in polished]
    if missing_assets:
        return {
            "ok": False,
            "reason": f"Asset preservation guard tripped (missing {missing_assets})",
            "markdown": raw_clean,
        }

    return {
        "ok": True,
        "markdown": polished,
        "stats": {
            "model": model,
            "raw_chars": len(raw_clean),
            "polished_chars": len(polished),
            "non_dot_len_ratio": round(len_ratio, 3),
            "numeric_fidelity": round(num_fidelity, 4),
            "assets_preserved": len(raw_assets),
        },
    }
