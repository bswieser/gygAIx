"""
Book Pre-Read Engine: Front TOC, Back Glossary, Back Index, & Piecewise Page-Offset Calibration.

Scans a manual's structural navigation pages ONCE before linear reading and produces
`workspace/<book_id>/book_map.json`:
  - `chapters`: Hierarchical TOC chapters + subsections with printed & PDF page ranges
  - `page_anchors`: Piecewise (pdf_page, printed_page) calibration anchors handling mid-book offset shifts
  - `page_topics`: Per-printed-page expected topics harvested from the Index + TOC (injected as OCR hints)
  - `seed_glossary`: Built-in Glossary Term -> Definition map (seeds live glossary to prevent hallucinations)
  - `seed_metanyms` & `index_metanyms`: Authentic aliases ("(Also gp)", "Taxes see Money", "X.P. see Experience")
  - `see_also_edges` & `cross_book_refs`: Semantic graph edges discovered before body reading even begins

Usage:
    py -u -m src.prereader books/dmg.pdf
    py -u -m src.prereader books/dmg.pdf --toc 4-7 --glossary 227-230 --index 231-235
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pypdfium2 as pdfium
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.book_cursor import (
    OllamaClient,
    pil_to_b64,
    resolve_pdf_page_from_anchors,
)
from src.layout_engine import HybridLayoutEngine
from src.pdf_loader import extract_pdf_pages, parse_page_spec


DEFAULT_VLM_URL = "http://192.168.0.9:11434"
DEFAULT_OCR_MODEL = "richardyoung/olmocr2:7b-q8"
DEFAULT_VISION_MODEL = "gemma4:latest"


# ======================================================================
# Fast Column Slicer for Dense TOC / Glossary / Index Pages
# ======================================================================
def _detect_columns_and_slice(
    hi_img: Image.Image,
    expected_cols: int = 2,
    max_half_height: int = 1550,
    max_dim: int = 1400,
) -> list[Image.Image]:
    """
    Splits a dense TOC/Glossary (2-col) or Index (2 or 3-col) page into crisp vertical
    column strips (and top/bottom halves if tall) using vertical & horizontal ink valleys.
    Prevents small VLMs from being overwhelmed by 150-line full pages while keeping
    dot-leader lines (`HIRELINGS ....... 28`) completely intact inside each column!
    """
    rgb = hi_img.convert("RGB")
    w, h = rgb.size
    # Trim top 5.5% running header and bottom 4.5% page number margin
    top_y = int(h * 0.055)
    bot_y = int(h * 0.955)
    body = rgb.crop((0, top_y, w, bot_y))
    bw, bh = body.size

    gray = np.array(body.convert("L"))
    ink = (gray < 205).astype(np.uint8)
    v_proj = np.mean(ink, axis=0)

    def find_valley(frac: float, search_frac: float = 0.06) -> tuple[int, float]:
        lo = max(1, int(bw * (frac - search_frac)))
        hi = min(bw - 1, int(bw * (frac + search_frac)))
        idx = lo + int(np.argmin(v_proj[lo:hi]))
        return idx, float(v_proj[idx])

    xs = [0]
    if expected_cols == 3:
        x1, d1 = find_valley(1.0 / 3.0, 0.05)
        x2, d2 = find_valley(2.0 / 3.0, 0.05)
        if d1 < 0.06 and d2 < 0.06:
            xs.extend([x1, x2])
        else:
            # Fallback to 2 columns if not cleanly 3-column
            xm, dm = find_valley(0.50, 0.06)
            if dm < 0.06:
                xs.append(xm)
    elif expected_cols == 2:
        xm, dm = find_valley(0.50, 0.06)
        if dm < 0.06:
            xs.append(xm)
    xs.append(bw)

    crops: list[Image.Image] = []
    for ci in range(len(xs) - 1):
        cx1 = max(0, xs[ci] - 8)
        cx2 = min(bw, xs[ci + 1] + 8)
        col_img = body.crop((cx1, 0, cx2, bh))
        col_gray = gray[:, cx1:cx2]
        col_ink = (col_gray < 205).astype(np.uint8)
        # Skip nearly empty columns
        if float(np.mean(col_ink)) < 0.004:
            continue

        # Split tall columns into 2 clean horizontal whitespace-valley halves for crisp small-VLM OCR
        if bh > max_half_height:
            h_proj = np.mean(col_ink, axis=1)
            lo = int(bh * 0.42)
            hi = int(bh * 0.58)
            mid_y = lo + int(np.argmin(h_proj[lo:hi]))
            halves = [
                col_img.crop((0, 0, col_img.width, min(bh, mid_y + 10))),
                col_img.crop((0, max(0, mid_y - 10), col_img.width, bh)),
            ]
        else:
            halves = [col_img]

        for strip in halves:
            sw, sh = strip.size
            if max(sw, sh) > max_dim:
                sc = max_dim / float(max(sw, sh))
                strip = strip.resize((max(1, int(sw * sc)), max(1, int(sh * sc))), Image.Resampling.LANCZOS)
            crops.append(strip)

    return crops


# ======================================================================
# Parsers: Table of Contents, Glossary, & Back-of-Book Index
# ======================================================================
def parse_toc_text(raw_pages: list[dict[str, Any]], book_map: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """
    Parses OCR'd Table of Contents lines into hierarchical `chapters` + `toc_by_page`.
    Handles dot leaders (`HIRELINGS ........ 28`), em-dash subsections (`— Standard Hirelings ... 28`),
    and appendices (`APPENDIX E: ALPHABETICAL RECAPITULATION OF MONSTERS ... 196`).
    """
    entries: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()

    for rp in raw_pages:
        text = rp.get("text", "")
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or len(line) < 4:
                continue
            # Ignore pure header/banner lines
            up = line.upper()
            if up in ("TABLE OF CONTENTS", "CONTENTS", "ADVANCED DUNGEONS & DRAGONS", "DUNGEON MASTERS GUIDE"):
                continue

            # Match trailing page number (with dots, spaces, or leaders)
            m = re.match(r"^([—–\-\*•\s]*)(.+?)(?:[\.\s_…]{2,}|\s+)(\d{1,3})\s*$", line)
            if not m:
                continue
            prefix, raw_title, pnum_str = m.group(1), m.group(2), m.group(3)
            pnum = int(pnum_str)
            if pnum <= 0 or pnum > 600:
                continue

            title = re.sub(r"[\._…]+$", "", raw_title).strip(" -—–:*•|")
            title = re.sub(r"\s+", " ", title).strip()
            if len(title) < 2 or title.isdigit():
                continue

            is_sub = bool(re.search(r"[—–\-•]", prefix)) or (
                not title.isupper() and not title.upper().startswith(("APPENDIX", "PREFACE", "FOREWORD", "GLOSSARY", "INDEX", "INTRODUCTION"))
            )
            key = (title.upper(), pnum)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            entries.append({"title": title, "printed_page": pnum, "is_sub": is_sub})

    # Group into hierarchical chapters
    chapters: list[dict[str, Any]] = []
    toc_by_page: dict[str, list[str]] = {}

    for ent in entries:
        p_key = str(ent["printed_page"])
        toc_by_page.setdefault(p_key, [])
        if ent["title"] not in toc_by_page[p_key]:
            toc_by_page[p_key].append(ent["title"])

        if not ent["is_sub"] or not chapters:
            chapters.append(
                {
                    "title": ent["title"],
                    "printed_start": ent["printed_page"],
                    "printed_end": ent["printed_page"],
                    "pdf_start": resolve_pdf_page_from_anchors(ent["printed_page"], book_map),
                    "pdf_end": resolve_pdf_page_from_anchors(ent["printed_page"], book_map),
                    "subsections": [],
                }
            )
        else:
            chapters[-1]["subsections"].append({"title": ent["title"], "printed_page": ent["printed_page"]})

    # Compute printed_end and pdf_end for each chapter using the next chapter's start page
    total_pages = int(book_map.get("total_pages") or 240)
    for i, ch in enumerate(chapters):
        if i + 1 < len(chapters):
            nxt_start = chapters[i + 1]["printed_start"]
            ch["printed_end"] = max(ch["printed_start"], nxt_start - 1 if nxt_start > ch["printed_start"] else nxt_start)
        else:
            # Last chapter extends to end of book (or last subsection)
            sub_max = max([s["printed_page"] for s in ch["subsections"]], default=ch["printed_start"])
            ch["printed_end"] = max(ch["printed_start"], sub_max, total_pages - 1)

        # Ensure printed_end covers all its subsections
        if ch["subsections"]:
            ch["printed_end"] = max(ch["printed_end"], max(s["printed_page"] for s in ch["subsections"]))

        ch["pdf_start"] = min(total_pages, resolve_pdf_page_from_anchors(ch["printed_start"], book_map))
        ch["pdf_end"] = min(total_pages, max(ch["pdf_start"], resolve_pdf_page_from_anchors(ch["printed_end"], book_map)))

    return chapters, toc_by_page


_TABLE_TITLE_CUE_RE = re.compile(r"\b(table|chart|matrix|matrices|list of spells|spell list|encounters?)\b", re.I)


def parse_list_of_tables_text(
    raw_pages: list[dict[str, Any]],
    book_map: dict[str, Any],
    *,
    chapters: Optional[list[dict[str, Any]]] = None,
    page_topics: Optional[dict[str, list[str]]] = None,
) -> list[dict[str, Any]]:
    """
    Parses dedicated 'List of Tables' / 'Index of Tables & Charts' pages into a structured
    `table_directory` (`[{title, printed_page, pdf_page, source}]`), and supplements it with
    any explicit table/chart/matrix entries discovered in the TOC or Back-of-Book Index.
    """
    directory: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()

    def _add(title: str, pnum: int, source: str) -> None:
        clean = re.sub(r"[\._…]+$", "", title).strip(" -—–:*•|")
        clean = re.sub(r"\s+", " ", clean).strip()
        if len(clean) < 3 or clean.isdigit() or pnum <= 0 or pnum > 600:
            return
        key = (clean.upper(), int(pnum))
        if key in seen:
            return
        seen.add(key)
        directory.append(
            {
                "title": clean,
                "printed_page": int(pnum),
                "pdf_page": resolve_pdf_page_from_anchors(int(pnum), book_map),
                "source": source,
            }
        )

    # 1. Dedicated List of Tables / Charts pages
    for rp in raw_pages or []:
        for raw_line in (rp.get("text") or "").splitlines():
            line = raw_line.strip()
            if not line or len(line) < 4:
                continue
            up = line.upper()
            if up in ("LIST OF TABLES", "TABLES AND CHARTS", "INDEX OF TABLES", "LIST OF CHARTS", "TABLES"):
                continue
            # Match `Title ....... 74` or `Title (p. 74)` or `Title, pp. 74-75`
            m = re.match(r"^[—–\-\*•\s]*(.+?)(?:[\.\s_…]{2,}|\s*\(?pp?\.?\s*|\s+)(\d{1,3})(?:\s*[-–]\s*\d{1,3})?\)?\s*$", line)
            if not m:
                continue
            _add(m.group(1), int(m.group(2)), "list_of_tables")

    # 2. Supplement from TOC chapters/subsections that explicitly name a Table / Chart / Matrix
    for ch in chapters or []:
        if _TABLE_TITLE_CUE_RE.search(ch.get("title") or ""):
            _add(ch["title"], int(ch.get("printed_start") or 0), "toc")
        for sub in ch.get("subsections") or []:
            if _TABLE_TITLE_CUE_RE.search(sub.get("title") or ""):
                _add(sub["title"], int(sub.get("printed_page") or 0), "toc")

    # 3. Supplement from Back-of-Book Index entries mentioning Table / Chart / Matrix
    for p_str, topics in (page_topics or {}).items():
        if not str(p_str).isdigit():
            continue
        pnum = int(p_str)
        for topic in topics or []:
            if _TABLE_TITLE_CUE_RE.search(topic or ""):
                _add(topic, pnum, "index")

    directory.sort(key=lambda x: (x["printed_page"], x["title"].lower()))
    return directory


def parse_glossary_text(raw_pages: list[dict[str, Any]]) -> tuple[dict[str, str], dict[str, list[str]], list[dict[str, Any]]]:
    """
    Parses Glossary `Term — Definition` entries, `(Also gp)` aliases, and `(see PHB, p. 120)` cross-book refs.
    """
    glossary: dict[str, str] = {}
    seed_metanyms: dict[str, list[str]] = {}
    cross_book_refs: list[dict[str, Any]] = []

    full_lines: list[str] = []
    for rp in raw_pages:
        for ln in rp.get("text", "").splitlines():
            s = ln.strip()
            if s and s.upper() not in ("GLOSSARY", "GLOSSARY OF TERMS"):
                full_lines.append(s)

    cur_term: Optional[str] = None
    cur_parts: list[str] = []

    def flush():
        nonlocal cur_term, cur_parts
        if cur_term and cur_parts:
            defn = re.sub(r"\s+", " ", " ".join(cur_parts)).strip()
            if defn:
                glossary[cur_term] = defn
                # Harvest inline aliases: (Also gp), (also called ...), (a.k.a. ...)
                for am in re.finditer(r"\((?:also|a\.k\.a\.?|abbr\.?|see)\s+([A-Za-z0-9\.\- /]{1,30})\)", defn, re.I):
                    alias = am.group(1).strip(" .,;:")
                    if alias and not re.match(r"^(?:PHB|MM|DMG|p\.|pp\.)", alias, re.I):
                        seed_metanyms.setdefault(cur_term, [])
                        if alias not in seed_metanyms[cur_term]:
                            seed_metanyms[cur_term].append(alias)
                # Harvest explicit cross-book citations: (see PHB, p. 120)
                for bm in re.finditer(r"\b(PHB|Players?\s+Handbook|MM|Monster\s+Manual|DDG|Deities\s*(?:&|and)\s*Demigods)\s*,?\s*(?:pp?\.\s*(\d+))?", defn, re.I):
                    cross_book_refs.append(
                        {
                            "source_term": cur_term,
                            "target_book": bm.group(1),
                            "target_page": int(bm.group(2)) if bm.group(2) else None,
                        }
                    )
        cur_term = None
        cur_parts = []

    entry_re = re.compile(
        r"^(?:\*\*([A-Za-z0-9][A-Za-z0-9 /\-'&\.\(\)]{1,45})\*\*|([A-Za-z0-9][A-Za-z0-9 /\-'&\.\(\)]{1,45}))\s*(?:—|–|--|:|-)\s+(.+)$"
    )
    for ln in full_lines:
        m = entry_re.match(ln)
        if m:
            cand_term = (m.group(1) or m.group(2) or "").strip(" *_-:")
            rest = m.group(3).strip()
            # Ensure term isn't a long mid-sentence clause
            if 1 <= len(cand_term.split()) <= 5 and len(cand_term) <= 42:
                flush()
                cur_term = cand_term
                cur_parts = [rest]
                continue
        if cur_term:
            # Handle hyphenated word wrap cleanly
            if cur_parts and cur_parts[-1].endswith("-"):
                cur_parts[-1] = cur_parts[-1][:-1] + ln
            else:
                cur_parts.append(ln)
    flush()

    return glossary, seed_metanyms, cross_book_refs


def parse_index_text(raw_pages: list[dict[str, Any]]) -> tuple[dict[str, list[str]], dict[str, list[str]], list[dict[str, str]]]:
    """
    Parses Back-of-Book Index entries into:
      - `page_topics`: { "34": ["Weapon Maker (expert hireling)", "Henchmen", ...], ... }
      - `index_metanyms`: { "Experience": ["X.P."], "Money": ["Taxes"], ... }
      - `see_also_edges`: [ {"source": "Hirelings", "target": "Henchmen"}, ... ]
    """
    page_topics: dict[str, list[str]] = {}
    index_metanyms: dict[str, list[str]] = {}
    see_also_edges: list[dict[str, str]] = []

    current_head: Optional[str] = None

    for rp in raw_pages:
        for raw_ln in rp.get("text", "").splitlines():
            ln = raw_ln.strip()
            if not ln or len(ln) < 3:
                continue
            if ln.upper() in ("INDEX", "GENERAL INDEX") or (len(ln) == 1 and ln.isalpha()):
                continue

            # 1. `Term see Canonical` (authentic metanym!)
            m_see = re.match(r"^([A-Za-z0-9][A-Za-z0-9 \.\-'/()]{1,45?}?)[,\s]+\bsee\s+(?!also\b)([A-Za-z][A-Za-z0-9 \.\-'/()]{1,45})$", ln, re.I)
            if not m_see:
                m_see = re.match(r"^([A-Za-z0-9][A-Za-z0-9 \.\-'/()]{1,45})\s+see\s+(?!also\b)([A-Za-z][A-Za-z0-9 \.\-'/()]{1,45})$", ln, re.I)
            if m_see:
                alias = m_see.group(1).strip(" ,.;:*")
                canon = m_see.group(2).strip(" ,.;:*")
                if alias and canon and alias.lower() != canon.lower():
                    index_metanyms.setdefault(canon, [])
                    if alias not in index_metanyms[canon]:
                        index_metanyms[canon].append(alias)
                    current_head = alias
                continue

            # 2. `See also Target1, Target2`
            m_sa = re.match(r"^(?:([A-Za-z][A-Za-z0-9 \.\-'/()]{1,40})[,\s]+)?\bsee\s+also\s+(.+)$", ln, re.I)
            if m_sa:
                src = (m_sa.group(1) or current_head or "").strip(" ,.;:*")
                targets = [t.strip(" ,.;:*") for t in re.split(r"[,;]", m_sa.group(2)) if t.strip(" ,.;:*")]
                if src:
                    for tgt in targets:
                        if tgt.lower() != src.lower():
                            see_also_edges.append({"source": src, "target": tgt})
                continue

            # 3. `Topic ... 34, 66-67, 112` (or combined DMG; PHB index like `61-84; 104-105`)
            # Find trailing list of page numbers/ranges (allowing optional `; PHB pages` tail)
            m_pg = re.match(
                r"^([—–\-\s]*)(.+?)[,\.\s_…]+((?:\d{1,3}(?:\s*[-–]\s*\d{1,3})?(?:\s*[,;]\s*)?)+)\s*$",
                ln,
            )
            if m_pg:
                prefix, raw_topic, nums_str = m_pg.group(1), m_pg.group(2), m_pg.group(3)
                # Combined DMG/PHB index lists THIS book's pages before `;`
                primary_nums = nums_str.split(";")[0].strip()
                topic = re.sub(r"[\._…]+$", "", raw_topic).strip(" ,.;:*—–-")
                topic = re.sub(r"\s+", " ", topic).strip()
                if not topic or len(topic) < 2:
                    continue
                is_sub = bool(re.search(r"[—–\-]", prefix)) or raw_ln.startswith(("  ", "\t"))
                if not is_sub:
                    current_head = topic
                    full_topic = topic
                else:
                    full_topic = f"{current_head}: {topic}" if current_head else topic

                # Expand page numbers & ranges (cap range span <= 15 to avoid garbage)
                for part in re.split(r"[,]", primary_nums):
                    part = part.strip()
                    rm = re.match(r"^(\d{1,3})\s*[-–]\s*(\d{1,3})$", part)
                    if rm:
                        a, b = int(rm.group(1)), int(rm.group(2))
                        if 0 < a <= b <= 600 and (b - a) <= 15:
                            for p in range(a, b + 1):
                                pk = str(p)
                                page_topics.setdefault(pk, [])
                                if full_topic not in page_topics[pk]:
                                    page_topics[pk].append(full_topic)
                    elif part.isdigit():
                        p = int(part)
                        if 0 < p <= 600:
                            pk = str(p)
                            page_topics.setdefault(pk, [])
                            if full_topic not in page_topics[pk]:
                                page_topics[pk].append(full_topic)

    return page_topics, index_metanyms, see_also_edges


# ======================================================================
# BookPreReader Orchestrator
# ======================================================================
class BookPreReader:
    def __init__(
        self,
        pdf_path: Path,
        book_id: Optional[str] = None,
        vlm_url: str = DEFAULT_VLM_URL,
        ocr_model: str = DEFAULT_OCR_MODEL,
        vision_model: str = DEFAULT_VISION_MODEL,
        log_fn: Callable[[str], None] = print,
    ):
        self.pdf_path = Path(pdf_path).resolve()
        self.book_id = (book_id or self.pdf_path.stem).lower()
        self.out_dir = ROOT / "workspace" / self.book_id
        self.pages_dir = self.out_dir / "pages"
        self.layouts_dir = self.out_dir / "layouts"
        self.cache_dir = self.out_dir / "preread_cache"
        for d in (self.out_dir, self.pages_dir, self.layouts_dir, self.cache_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.legacy_dir = ROOT / self.book_id if (ROOT / self.book_id / "p-1" / "original").exists() else None
        self.client = OllamaClient(vlm_url, timeout_s=180)
        self.online = self.client.is_reachable()
        self.ocr_model = self.client.resolve_model(ocr_model, ["gemma4:latest", "qwen3-vl:8b"]) if self.online else ocr_model
        self.vision_model = self.client.resolve_model(vision_model, ["qwen3-vl:8b", ocr_model]) if self.online else vision_model
        self.log = log_fn

        doc = pdfium.PdfDocument(str(self.pdf_path))
        self.total_pages = len(doc)
        doc.close()

    def _get_page_entry(self, pnum: int) -> dict[str, Any]:
        entries = extract_pdf_pages(
            pdf_path=self.pdf_path,
            out_pages_dir=self.pages_dir,
            dpi=300,
            pages=[pnum],
            existing_dmg_dir=self.legacy_dir,
        )
        return entries[0]

    def _read_top_header(self, pnum: int) -> str:
        """Fast ~0.3s top-banner probe via gemma4 (`think=False`) to detect CONTENTS / GLOSSARY / INDEX."""
        cache = self.cache_dir / f"hdr_p-{pnum}.txt"
        if cache.exists():
            return cache.read_text(encoding="utf-8").strip()

        entry = self._get_page_entry(pnum)
        with Image.open(entry["highres_path"]) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            top_strip = rgb.crop((0, 0, w, int(h * 0.14)))
            if max(top_strip.size) > 900:
                sc = 900 / float(max(top_strip.size))
                top_strip = top_strip.resize((int(top_strip.width * sc), int(top_strip.height * sc)), Image.Resampling.LANCZOS)
            txt = self.client.chat(
                self.vision_model,
                "Read ONLY the main title or running header text at the top of this book page (plain text, max 8 words). If none, reply NONE.",
                images_b64=[pil_to_b64(top_strip)],
                num_predict=32,
                think=False,
            )
        cache.write_text(txt, encoding="utf-8")
        return txt.strip()

    def locate_structural_pages(
        self,
        toc_override: Optional[list[int]] = None,
        glossary_override: Optional[list[int]] = None,
        index_override: Optional[list[int]] = None,
    ) -> tuple[list[int], list[int], list[int]]:
        """Auto-detects front TOC (first 10 pages) and back Glossary/Index (last 18 pages) unless overridden."""
        toc_pages = list(toc_override) if toc_override else []
        glossary_pages = list(glossary_override) if glossary_override else []
        index_pages = list(index_override) if index_override else []
        tables_toc_pages: list[int] = []

        if not toc_pages:
            self.log("Scanning front pages (1..10) for Table of Contents & List of Tables...")
            in_toc = False
            for p in range(1, min(11, self.total_pages + 1)):
                hdr = self._read_top_header(p).upper()
                if any(k in hdr for k in ("LIST OF TABLES", "TABLES AND CHARTS", "LIST OF CHARTS", "INDEX OF TABLES")):
                    tables_toc_pages.append(p)
                    self.log(f"  p-{p}: detected LIST OF TABLES ({hdr})")
                elif "CONTENTS" in hdr:
                    toc_pages.append(p)
                    in_toc = True
                    self.log(f"  p-{p}: detected TOC header ({hdr})")
                elif in_toc:
                    if hdr in ("NONE", "") or "PREFACE" not in hdr and "INTRODUCTION" not in hdr and len(toc_pages) < 4:
                        toc_pages.append(p)
                        self.log(f"  p-{p}: probable TOC continuation ({hdr})")
                    else:
                        break

        if not glossary_pages or not index_pages:
            back_start = max(1, self.total_pages - 17)
            self.log(f"Scanning back pages ({back_start}..{self.total_pages}) for Glossary, Index & List of Tables...")
            for p in range(back_start, self.total_pages + 1):
                hdr = self._read_top_header(p).upper()
                if any(k in hdr for k in ("LIST OF TABLES", "TABLES AND CHARTS", "INDEX OF TABLES", "LIST OF CHARTS")):
                    tables_toc_pages.append(p)
                    self.log(f"  p-{p}: detected LIST OF TABLES ({hdr})")
                elif not glossary_override and "GLOSSARY" in hdr:
                    glossary_pages.append(p)
                    self.log(f"  p-{p}: detected GLOSSARY ({hdr})")
                elif not index_override and "INDEX" in hdr:
                    index_pages.append(p)
                    self.log(f"  p-{p}: detected INDEX ({hdr})")

        self.detected_tables_toc_pages = sorted(set(tables_toc_pages))
        return sorted(set(toc_pages)), sorted(set(glossary_pages)), sorted(set(index_pages))

    def calibrate_page_anchors(self, extra_pages: Optional[list[int]] = None) -> tuple[list[dict[str, int]], int]:
        """
        Samples ~12 pages spread evenly across the book via fast `gemma4 (think=False)`
        to calibrate piecewise `(pdf_page, printed_page)` anchors (handles mid-book offset shifts!).
        """
        step = max(1, self.total_pages // 12)
        sample_pages = sorted(
            set(
                list(range(4, self.total_pages + 1, step))
                + [self.total_pages - 2, self.total_pages - 1]
                + (extra_pages or [])
            )
        )
        sample_pages = [p for p in sample_pages if 1 <= p <= self.total_pages]

        engine = HybridLayoutEngine()
        raw_anchors: list[tuple[int, int]] = []
        self.log(f"Calibrating piecewise page anchors across {len(sample_pages)} sample pages...")

        for p in sample_pages:
            entry = self._get_page_entry(p)
            pid = f"p-{p}"
            lpath = self.layouts_dir / f"layout_{pid}.json"
            if lpath.exists():
                layout = json.loads(lpath.read_text(encoding="utf-8"))
            else:
                layout = engine.analyze_page(entry["work_path"], page_id=pid, highres_path=entry["highres_path"])
                lpath.write_text(json.dumps(layout, indent=2), encoding="utf-8")

            pnum_blocks = [b for b in layout["blocks"] if b["role"] == "page_number"]
            with Image.open(entry["highres_path"]) as hi_img:
                rgb = hi_img.convert("RGB")
                w, h = rgb.size
                if pnum_blocks:
                    x1, y1, x2, y2 = pnum_blocks[0]["meta"]["highres_bbox"]
                    crop = rgb.crop((max(0, x1 - 24), max(0, y1 - 24), min(w, x2 + 24), min(h, y2 + 24)))
                else:
                    # Fallback: bottom center band where AD&D page numbers sit
                    crop = rgb.crop((int(w * 0.30), int(h * 0.91), int(w * 0.70), h))
                if min(crop.size) < 110:
                    fac = min(3.0, 110.0 / float(max(1, min(crop.size))))
                    crop = crop.resize((int(crop.width * fac), int(crop.height * fac)), Image.Resampling.LANCZOS)

                txt = self.client.chat(
                    self.vision_model,
                    "Read ONLY the printed page number in this crop. Output digits only (e.g., 34). If no page number is visible, reply NONE.",
                    images_b64=[pil_to_b64(crop)],
                    num_predict=16,
                    think=False,
                )
            m = re.search(r"\b(\d{1,4})\b", txt)
            if m:
                printed = int(m.group(1))
                if abs(printed - p) <= 25:
                    raw_anchors.append((p, printed))

        # Reject isolated OCR spikes (keep only anchors whose offset agrees with at least one neighbor or median)
        clean_anchors: list[dict[str, int]] = []
        if raw_anchors:
            offsets = [pr - pf for pf, pr in raw_anchors]
            med_off = int(round(float(np.median(offsets))))
            for i, (pf, pr) in enumerate(raw_anchors):
                off = pr - pf
                neighbors = []
                if i > 0:
                    neighbors.append(raw_anchors[i - 1][1] - raw_anchors[i - 1][0])
                if i + 1 < len(raw_anchors):
                    neighbors.append(raw_anchors[i + 1][1] - raw_anchors[i + 1][0])
                if abs(off - med_off) <= 4 or any(abs(off - no) <= 1 for no in neighbors):
                    # Enforce monotonic printed pages
                    if not clean_anchors or pr > clean_anchors[-1]["printed_page"]:
                        clean_anchors.append({"pdf_page": pf, "printed_page": pr, "offset": off})
        else:
            med_off = 0

        self.log(f"  Calibrated {len(clean_anchors)} anchors (median offset={med_off}): {[(a['pdf_page'], a['printed_page']) for a in clean_anchors]}")
        return clean_anchors, med_off

    def _decode_structural_page(self, pnum: int, kind: str, expected_cols: int, force: bool = False) -> str:
        cache_path = self.cache_dir / f"{kind}_p-{pnum}.txt"
        if cache_path.exists() and not force:
            return cache_path.read_text(encoding="utf-8")

        entry = self._get_page_entry(pnum)
        with Image.open(entry["highres_path"]) as hi_img:
            strips = _detect_columns_and_slice(hi_img, expected_cols=expected_cols)

        prompts = {
            "toc": (
                "Transcribe this AD&D 1e Table of Contents column verbatim line by line.\n"
                "- Keep EVERY section title, leading dash/em-dash (—) for subsections, and the EXACT page number at the end of each line.\n"
                "- Format each line cleanly like: TITLE ...... 28  or  — Subsection ...... 29\n"
                "- Output ONLY the transcribed lines."
            ),
            "glossary": (
                "Transcribe this AD&D 1e Glossary column verbatim.\n"
                "- Preserve every `Term — Definition` entry, parenthetical aliases like `(Also gp)`, and book citations like `(see PHB, p. 120)`.\n"
                "- Output ONLY the transcribed text."
            ),
            "tables_toc": (
                "Transcribe this AD&D 1e List of Tables / Charts column verbatim line by line.\n"
                "- Keep EVERY table or chart name and its EXACT page number at the end of each line.\n"
                "- Format each line cleanly like: TABLE NAME ...... 74\n"
                "- Output ONLY the transcribed lines."
            ),
            "index": (
                "Transcribe this AD&D 1e back-of-book Index column verbatim line by line.\n"
                "- Preserve EVERY topic entry, indented sub-entry, `see ...` / `See also ...` cross-reference, and EVERY page number or range (e.g., 34, 66-67).\n"
                "- Do NOT skip lines or guess numbers. Output ONLY the transcribed index lines."
            ),
        }
        prompt = prompts[kind]

        parts: list[str] = []
        for si, strip in enumerate(strips):
            txt = self.client.chat(
                self.ocr_model,
                prompt,
                images_b64=[pil_to_b64(strip)],
                num_predict=1800,
                think=False,
            )
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S | re.I).strip()
            if txt.startswith("```"):
                txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
                txt = re.sub(r"\s*```$", "", txt).strip()
            parts.append(txt)

        joined = "\n".join(parts)
        cache_path.write_text(joined, encoding="utf-8")
        return joined

    def run(
        self,
        toc_pages: Optional[list[int]] = None,
        glossary_pages: Optional[list[int]] = None,
        index_pages: Optional[list[int]] = None,
        tables_toc_pages: Optional[list[int]] = None,
        force: bool = False,
        stop_event=None,
    ) -> dict[str, Any]:
        if not self.online:
            raise RuntimeError(f"VLM Ollama server unreachable at {self.client.base_url}")

        t0 = time.perf_counter()
        self.log(f"=== BOOK PRE-READ: {self.pdf_path.name} ({self.total_pages} pages) ===")
        self.log(f"  VLM Host: {self.client.base_url} | OCR={self.ocr_model} | Vision={self.vision_model} | think=False")

        # 1. Locate structural pages
        toc_p, gloss_p, idx_p = self.locate_structural_pages(toc_pages, glossary_pages, index_pages)
        tbl_toc_p = sorted(set(tables_toc_pages)) if tables_toc_pages else list(getattr(self, "detected_tables_toc_pages", []))
        self.log(f"  Structural pages -> TOC={toc_p}, TablesTOC={tbl_toc_p}, Glossary={gloss_p}, Index={idx_p}")

        # 2. Piecewise page-offset calibration
        boundary_extras = [p for p in (toc_p[:1] + tbl_toc_p[:1] + gloss_p[:1] + idx_p[:1]) if p]
        anchors, med_offset = self.calibrate_page_anchors(extra_pages=boundary_extras)

        book_map: dict[str, Any] = {
            "book_id": self.book_id,
            "total_pages": self.total_pages,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "toc_pages": toc_p,
            "tables_toc_pages": tbl_toc_p,
            "glossary_pages": gloss_p,
            "index_pages": idx_p,
            "page_offset": med_offset,
            "page_anchors": anchors,
        }

        # 3. Decode & parse TOC (full-width horizontal bands so dot-leaders + page numbers never split!)
        raw_toc: list[dict[str, Any]] = []
        for p in toc_p:
            if stop_event and stop_event.is_set():
                break
            self.log(f"  Pre-reading TOC p-{p}...")
            raw_toc.append({"pdf_page": p, "text": self._decode_structural_page(p, "toc", expected_cols=1, force=force)})
        chapters, toc_by_page = parse_toc_text(raw_toc, book_map)
        self.log(f"  Parsed {len(chapters)} TOC chapters across {len(toc_by_page)} mapped pages.")

        # 4. Decode & parse Glossary
        raw_gloss: list[dict[str, Any]] = []
        for p in gloss_p:
            if stop_event and stop_event.is_set():
                break
            self.log(f"  Pre-reading Glossary p-{p}...")
            raw_gloss.append({"pdf_page": p, "text": self._decode_structural_page(p, "glossary", expected_cols=2, force=force)})
        seed_glossary, seed_metanyms, cross_book_refs = parse_glossary_text(raw_gloss)
        self.log(f"  Parsed {len(seed_glossary)} seed glossary terms, {len(seed_metanyms)} glossary aliases, {len(cross_book_refs)} cross-book refs.")

        # 5. Decode & parse Back-of-Book Index (2-column split)
        raw_idx: list[dict[str, Any]] = []
        for p in idx_p:
            if stop_event and stop_event.is_set():
                break
            self.log(f"  Pre-reading Index p-{p}...")
            raw_idx.append({"pdf_page": p, "text": self._decode_structural_page(p, "index", expected_cols=2, force=force)})
        page_topics, index_metanyms, see_also_edges = parse_index_text(raw_idx)
        self.log(f"  Parsed Index topics for {len(page_topics)} printed pages, {len(index_metanyms)} `see` metanyms, {len(see_also_edges)} `See also` edges.")

        # 6. Decode & parse dedicated List of Tables / Charts (plus TOC/Index table harvest)
        raw_tbl_toc: list[dict[str, Any]] = []
        for p in tbl_toc_p:
            if stop_event and stop_event.is_set():
                break
            self.log(f"  Pre-reading List of Tables p-{p}...")
            raw_tbl_toc.append({"pdf_page": p, "text": self._decode_structural_page(p, "tables_toc", expected_cols=2, force=force)})
        table_directory = parse_list_of_tables_text(raw_tbl_toc, book_map, chapters=chapters, page_topics=page_topics)
        self.log(f"  Compiled Table Directory with {len(table_directory)} named tables/charts.")

        # Legacy flat toc dict for backward compatibility
        flat_toc = {p: ", ".join(titles) for p, titles in toc_by_page.items()}

        book_map.update(
            {
                "chapters": chapters,
                "toc_by_page": toc_by_page,
                "toc": flat_toc,
                "table_directory": table_directory,
                "page_topics": page_topics,
                "seed_glossary": seed_glossary,
                "seed_metanyms": seed_metanyms,
                "index_metanyms": index_metanyms,
                "see_also_edges": see_also_edges,
                "cross_book_refs": cross_book_refs,
                "stats": {
                    "chapters": len(chapters),
                    "table_directory": len(table_directory),
                    "glossary_terms": len(seed_glossary),
                    "indexed_pages": len(page_topics),
                    "index_metanyms": len(index_metanyms),
                    "see_also_edges": len(see_also_edges),
                    "cross_book_refs": len(cross_book_refs),
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                },
                "token_stats": dict(self.client.stats),
            }
        )

        map_path = self.out_dir / "book_map.json"
        map_path.write_text(json.dumps(book_map, indent=2, ensure_ascii=False), encoding="utf-8")

        # Also seed/merge workspace/<book_id>/glossary.json immediately so Studio Glossary tab works right away
        gloss_path = self.out_dir / "glossary.json"
        existing_gloss = json.loads(gloss_path.read_text(encoding="utf-8")) if gloss_path.exists() else {}
        merged_gloss = {**seed_glossary, **existing_gloss}
        gloss_path.write_text(json.dumps(merged_gloss, indent=2, ensure_ascii=False), encoding="utf-8")

        self.log(
            f"[PRE-READ COMPLETE] Saved {map_path} in {book_map['stats']['elapsed_s']}s | "
            f"tokens: prompt={self.client.stats['prompt_tokens']}, eval={self.client.stats['eval_tokens']}, "
            f"thinking_chars={self.client.stats['thinking_chars']}"
        )
        return book_map


def main():
    parser = argparse.ArgumentParser(description="Pre-read a D&D manual's TOC, Glossary, Index, and page anchors.")
    parser.add_argument("pdf", type=Path, help="Path to source book PDF (e.g., books/dmg.pdf)")
    parser.add_argument("--book-id", type=str, default=None)
    parser.add_argument("--vlm-url", type=str, default=DEFAULT_VLM_URL)
    parser.add_argument("--toc", type=str, default=None, help="Manual TOC PDF pages, e.g. '4-7'")
    parser.add_argument("--tables-toc", type=str, default=None, help="Manual List of Tables/Charts PDF pages, e.g. '8-9'")
    parser.add_argument("--glossary", type=str, default=None, help="Manual Glossary PDF pages, e.g. '227-230'")
    parser.add_argument("--index", type=str, default=None, help="Manual Index PDF pages, e.g. '231-235'")
    parser.add_argument("--force", action="store_true", help="Ignore cached TOC/Glossary/Index OCR files")
    args = parser.parse_args()

    pr = BookPreReader(pdf_path=args.pdf, book_id=args.book_id, vlm_url=args.vlm_url)
    pr.run(
        toc_pages=parse_page_spec(args.toc, max_page=pr.total_pages),
        glossary_pages=parse_page_spec(args.glossary, max_page=pr.total_pages),
        index_pages=parse_page_spec(args.index, max_page=pr.total_pages),
        tables_toc_pages=parse_page_spec(args.tables_toc, max_page=pr.total_pages),
        force=args.force,
    )


if __name__ == "__main__":
    main()
