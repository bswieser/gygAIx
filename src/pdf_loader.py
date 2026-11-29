"""
Zero-config PDF-to-300-DPI-PNG extractor using pypdfium2 (already installed) or PyMuPDF.
Eliminates manual PowerShell splitting scripts: pass any book PDF and get cached,
resumable high-resolution page PNGs ready for HybridLayoutEngine & BookCursor.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pypdfium2 as pdfium


def extract_pdf_pages(
    pdf_path: str | Path,
    out_pages_dir: str | Path,
    dpi: int = 300,
    pages: Optional[list[int]] = None,
    existing_dmg_dir: Optional[str | Path] = None,
) -> list[dict]:
    """
    Renders a PDF into high-res PNGs (1-based page numbers) with automatic caching.
    If `existing_dmg_dir` contains pre-rendered `p-<N>/original/dmg-<N>.png`, reuses them
    without re-rendering.

    Returns a sorted list of page descriptors:
        [{"pdf_page": int, "page_id": "p-N", "highres_path": Path, "work_path": Path}, ...]
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    out_pages_dir = Path(out_pages_dir)
    out_pages_dir.mkdir(parents=True, exist_ok=True)
    existing_dir = Path(existing_dmg_dir) if existing_dmg_dir else None

    doc = pdfium.PdfDocument(str(pdf_path))
    total_pages = len(doc)
    target_pages = pages if pages is not None else list(range(1, total_pages + 1))
    scale = dpi / 72.0

    results: list[dict] = []
    rendered_count = 0
    reused_count = 0

    for pnum in target_pages:
        if pnum < 1 or pnum > total_pages:
            continue
        pid = f"p-{pnum}"

        # Reuse pre-existing extracted high-res PNG if present (e.g., D:\D-and-D\dmg\p-34\original\dmg-34.png)
        if existing_dir:
            legacy_png = existing_dir / pid / "original" / f"{pdf_path.stem}-{pnum}.png"
            legacy_jpg = existing_dir / pid / f"{pid}.jpg"
            if legacy_png.exists():
                results.append(
                    {
                        "pdf_page": pnum,
                        "page_id": pid,
                        "highres_path": legacy_png,
                        "work_path": legacy_jpg if legacy_jpg.exists() else legacy_png,
                    }
                )
                reused_count += 1
                continue

        png_path = out_pages_dir / f"{pid}.png"
        if not png_path.exists():
            page = doc[pnum - 1]
            bitmap = page.render(scale=scale)
            pil_img = bitmap.to_pil()
            pil_img.save(png_path, format="PNG")
            page.close()
            rendered_count += 1
        else:
            reused_count += 1

        results.append(
            {
                "pdf_page": pnum,
                "page_id": pid,
                "highres_path": png_path,
                "work_path": png_path,
            }
        )

    doc.close()
    print(
        f"[PDF] {pdf_path.name} ({total_pages} pages total): "
        f"ready={len(results)} (rendered={rendered_count}, cached/reused={reused_count})"
    )
    return results


def parse_page_spec(spec: Optional[str], max_page: Optional[int] = None) -> Optional[list[int]]:
    """Parses strings like '1,10,18,34-36,204' into sorted 1-based page numbers."""
    if not spec:
        return None
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(\d+)\s*-\s*(\d+)$", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            pages.update(range(min(a, b), max(a, b) + 1))
        elif part.isdigit():
            pages.add(int(part))
    out = sorted(pages)
    if max_page is not None:
        out = [p for p in out if 1 <= p <= max_page]
    return out
