"""
Single-Command Book Ingestion CLI: PDF -> Pages -> Hybrid Layout -> BookCursor -> 768-d Semantic Index.

Examples:
    # Full pipeline on a slice of DMG pages (with Ollama running)
    py -m src.ingest books/dmg.pdf --pages 1,10,18,34,35,97,204,230

    # Fast offline dry-run (verifies PDF extraction, layout, cropping, slicing, & SQLite 768-d index without Ollama)
    py -m src.ingest books/dmg.pdf --pages 1,10,18,34,35,97,204,230 --dry-run

    # Ingest a brand-new book PDF end-to-end (e.g., Player's Handbook)
    py -m src.ingest books/ph.pdf --pages 1-10 --dry-run

    # Query the indexed knowledge base after ingestion
    py -m src.ingest --query "how much does a sage cost per day"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.book_cursor import BookCursor, DecoderConfig, DivideAndConquerDecoder
from src.layout_engine import HybridLayoutEngine, render_overlay
from src.pdf_loader import extract_pdf_pages, parse_page_spec
from src.prereader import BookPreReader
from src.semantic_index import DEFAULT_EMBED_URL, Embedder768, RulesKnowledgeBase


DEFAULT_VLM_URL = "http://192.168.0.9:11434"


def _resolve_chapter_pages(book_map: dict, chapter_query: str) -> list[int]:
    q = chapter_query.strip().lower()
    for ch in book_map.get("chapters") or []:
        if q in ch.get("title", "").lower():
            return list(range(int(ch["pdf_start"]), int(ch["pdf_end"]) + 1))
    raise ValueError(f"Chapter '{chapter_query}' not found in book_map.json. Run with --preread first.")


def ingest_book(
    pdf_path: Path,
    book_id: str | None = None,
    pages_spec: str | None = None,
    chapter: str | None = None,
    run_preread: bool = False,
    ref_books: list[str] | None = None,
    dpi: int = 300,
    vlm_url: str = DEFAULT_VLM_URL,
    embed_url: str = DEFAULT_EMBED_URL,
    dry_run: bool = False,
    layout_only: bool = False,
    render_overlays: bool = True,
    force_decode: bool = False,
) -> dict:
    t0 = time.perf_counter()
    pdf_path = pdf_path.resolve()
    book_id = book_id or pdf_path.stem.lower()
    out_dir = ROOT / "workspace" / book_id
    pages_dir = out_dir / "pages"
    layouts_dir = out_dir / "layouts"
    overlays_dir = out_dir / "overlays"
    layouts_dir.mkdir(parents=True, exist_ok=True)

    # Optional Stage 0: Pre-Read TOC, Glossary, Index, & Piecewise Page Anchors
    map_path = out_dir / "book_map.json"
    if run_preread and not dry_run:
        pr = BookPreReader(pdf_path=pdf_path, book_id=book_id, vlm_url=vlm_url)
        pr.run(force=force_decode)
    book_map = json.loads(map_path.read_text(encoding="utf-8")) if map_path.exists() else None

    # Reuse existing D:\D-and-D\dmg\p-*\original\dmg-*.png when ingesting dmg.pdf!
    legacy_dir = ROOT / book_id if (ROOT / book_id / "p-1" / "original").exists() else None
    if chapter:
        if not book_map or not book_map.get("chapters"):
            raise RuntimeError("No book_map.json chapters found. Run with --preread first.")
        target_pages = _resolve_chapter_pages(book_map, chapter)
        print(f"Resolved chapter '{chapter}' -> PDF pages {target_pages[0]}..{target_pages[-1]}")
    else:
        target_pages = parse_page_spec(pages_spec)

    print(f"=== [1/5] PDF EXTRACTION: {pdf_path.name} (book_id={book_id}) ===")
    page_entries = extract_pdf_pages(
        pdf_path=pdf_path,
        out_pages_dir=pages_dir,
        dpi=dpi,
        pages=target_pages,
        existing_dmg_dir=legacy_dir,
    )

    print(f"\n=== [2/5] HYBRID LAYOUT ENGINE ({len(page_entries)} pages) ===")
    engine = HybridLayoutEngine()
    layout_records = []
    for entry in page_entries:
        pid = entry["page_id"]
        layout_path = layouts_dir / f"layout_{pid}.json"
        layout = engine.analyze_page(
            image_path=entry["work_path"],
            page_id=pid,
            highres_path=entry["highres_path"],
        )
        layout_path.write_text(json.dumps(layout, indent=2), encoding="utf-8")
        if render_overlays:
            render_overlay(entry["work_path"], layout, overlays_dir / f"overlay_{pid}.jpg")
        meta = layout["page_metadata"]
        print(
            f"  {pid:6s} | {meta['page_type']:19s} | rot={meta['body_rotation_deg']:2d}deg | "
            f"blocks={meta['total_reading_blocks']:2d} | art={meta['total_illustrations']}"
        )
        layout_records.append({"pdf_page": entry["pdf_page"], "page_id": pid, "layout": layout})

    if layout_only:
        print(f"\n[DONE - LAYOUT ONLY] Elapsed: {time.perf_counter() - t0:.2f}s -> {out_dir}")
        return {"book_id": book_id, "pages": len(layout_records), "out_dir": str(out_dir)}

    print(f"\n=== [3/5] BOOK PRE-READ & DIVIDE-AND-CONQUER CURSOR ===")
    dec_cfg = DecoderConfig(ollama_url=vlm_url, dry_run=dry_run, enable_thinking=False)
    decoder = DivideAndConquerDecoder(dec_cfg)
    mode_label = (
        f"ONLINE VLM ({vlm_url} | {decoder.ocr_model} / {decoder.vision_model} | think=False)"
        if decoder.online
        else "OFFLINE DRY-RUN (Ollama not active — cropping/slicing/indexing pipeline verified)"
    )
    print(f"  Decoder mode: {mode_label}")

    cursor = BookCursor(book_id=book_id, output_dir=out_dir, decoder=decoder, reference_books=ref_books)
    if cursor.reference_books:
        print(f"  Reference Corpus active: {cursor.reference_books} ({len(cursor.reference_terms)} shared terms)")
    if not (cursor.book_map.get("page_anchors") or []):
        bmap = cursor.calibrate_book_map(layout_records)
        print(f"  Calibrated page offset: printed_page = pdf_page + ({bmap.get('page_offset', 0)})")
    else:
        print(
            f"  Loaded pre-read book_map.json: {len(cursor.book_map.get('chapters', []))} chapters, "
            f"{len(cursor.book_map.get('page_anchors', []))} anchors, "
            f"{len(cursor.state.live_glossary)} glossary terms"
        )

    decoded_pages = []
    for rec in layout_records:
        pdoc = cursor.read_page(rec["pdf_page"], rec["layout"], force=force_decode)
        decoded_pages.append(pdoc)
        print(
            f"  Read {rec['page_id']:6s} -> printed={str(pdoc.get('printed_page')):4s} | "
            f"blocks={len(pdoc['blocks']):2d} | glossary={len(cursor.state.live_glossary)} terms"
        )

    if decoder.online:
        ts = decoder.client.stats
        print(
            f"  VLM Token Telemetry: calls={ts['calls']} | prompt_tok={ts['prompt_tokens']} | "
            f"eval_tok={ts['eval_tokens']} | thinking_chars={ts['thinking_chars']} | vlm_time={ts['elapsed_s']}s"
        )

    print(f"\n=== [4/5] BOOK ASSEMBLY (Markdown + JSON + Tables + Glossary) ===")
    artifacts = cursor.assemble_book(decoded_pages)
    for k, p in artifacts.items():
        print(f"  Wrote {k:14s}: {p}")

    print(f"\n=== [5/5] SEMANTIC CHUNKS (INTENT) + 768-D VECTOR & GRAPH INDEX ===")
    book_json = json.loads(artifacts["book_json"].read_text(encoding="utf-8"))
    glossary_json = json.loads(artifacts["glossary_json"].read_text(encoding="utf-8"))

    kb_path = ROOT / "knowledge" / "dnd_rules.db"
    embedder = Embedder768(embed_url=embed_url, dry_run=dry_run)
    print(f"  Embedder host: {embedder.embed_url} (online={embedder.online})")
    kb = RulesKnowledgeBase(kb_path, embedder=embedder)
    idx_stats = kb.index_book(book_json, glossary_json, book_map=cursor.book_map)
    print(f"  Indexed {idx_stats['nodes_indexed']} nodes & {idx_stats['edges_indexed']} graph edges")
    print(f"  Embeddings: {idx_stats['embedding_dim']}-d via {idx_stats['embedding_models']}")
    print(f"  Knowledge DB: {idx_stats['db_path']}")
    print(f"\n[COMPLETE] Total elapsed: {time.perf_counter() - t0:.2f}s")

    return {
        "book_id": book_id,
        "out_dir": str(out_dir),
        "artifacts": {k: str(v) for k, v in artifacts.items()},
        "index_stats": idx_stats,
        "vlm_stats": dict(decoder.client.stats),
    }


def main():
    parser = argparse.ArgumentParser(description="Single-command D&D Book-to-Knowledge Ingestion CLI.")
    parser.add_argument("pdf", nargs="?", type=Path, help="Path to source book PDF (e.g., books/dmg.pdf)")
    parser.add_argument("--book-id", type=str, default=None, help="Short book ID (defaults to PDF stem)")
    parser.add_argument("--pages", type=str, default=None, help="Optional page list/ranges, e.g., '1,10,34-35,204'")
    parser.add_argument("--chapter", type=str, default=None, help="Ingest a single chapter by name from book_map.json")
    parser.add_argument("--preread", action="store_true", help="Run Book Pre-Reader (TOC/Glossary/Index) before decoding")
    parser.add_argument("--ref-books", type=str, default=None, help="Comma-separated reference book IDs for shared OCR corpus hints (e.g. 'dmg,ph')")
    parser.add_argument("--dpi", type=int, default=300, help="Render DPI for new PDFs (default: 300)")
    parser.add_argument("--vlm-url", "--ollama-url", dest="vlm_url", type=str, default=DEFAULT_VLM_URL, help="LAN GPU Ollama URL for VLMs/OCR")
    parser.add_argument("--embed-url", type=str, default=DEFAULT_EMBED_URL, help="Localhost Ollama URL for 768-d embeddings")
    parser.add_argument("--dry-run", action="store_true", help="Run full pipeline without calling Ollama")
    parser.add_argument("--layout-only", action="store_true", help="Stop after PDF extraction & layout segmentation")
    parser.add_argument("--no-overlays", action="store_true", help="Skip rendering layout debug overlays")
    parser.add_argument("--force", action="store_true", help="Ignore cached decoded page JSONs")
    parser.add_argument("--query", type=str, default=None, help="Query the 768-d Rules Knowledge Base instead of ingesting")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if args.query:
        kb = RulesKnowledgeBase(
            ROOT / "knowledge" / "dnd_rules.db",
            embedder=Embedder768(embed_url=args.embed_url, dry_run=args.dry_run),
        )
        hits = kb.search_rules(args.query, top_k=args.top_k)
        print(json.dumps(hits, indent=2, ensure_ascii=False))
        return

    if not args.pdf:
        parser.error("Provide a PDF path (e.g., books/dmg.pdf) or use --query '...'")

    ingest_book(
        pdf_path=args.pdf,
        book_id=args.book_id,
        pages_spec=args.pages,
        chapter=args.chapter,
        run_preread=args.preread,
        ref_books=[b.strip().lower() for b in args.ref_books.split(",") if b.strip()] if args.ref_books else None,
        dpi=args.dpi,
        vlm_url=args.vlm_url,
        embed_url=args.embed_url,
        dry_run=args.dry_run,
        layout_only=args.layout_only,
        render_overlays=not args.no_overlays,
        force_decode=args.force,
    )


if __name__ == "__main__":
    main()
