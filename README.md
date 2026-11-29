# gygAIx

Building a local, autonomous AI Dungeon Master that learns and adjudicates tabletop RPG rules directly from published manuals — refusing to hallucinate mechanics or blend lore across unsupported systems.

*(The project name is an homage to Gary Gygax, substituting the `a` for `AI`.)*

---

## Dual-Engine Architecture

1. **Engine 1 — Document Ingestion Studio & Semantic Rules Graph *(Implemented & Runnable)*:**
   Converts scanned PDF manuals into clean, flowing Markdown + cropped visual assets (`.webp`) + Graphviz DOT diagrams + FSM/cell-grid maps + structured Markdown/JSON tables, then indexes intent-level semantic chunks into a **768-d vector + FTS5 + NetworkX Knowledge Graph** (`knowledge/dnd_rules.db`).
2. **Engine 2 — AI DM Runtime *(Roadmap)*:**
   A multi-agent Finite State Machine (`SCENE_PHASE -> INTENT_EXTRACTION -> MECHANICS_RESOLUTION -> STATE_UPDATE -> NARRATIVE_GENERATION`) backed by Engine 1's rules graph and dynamic tool registry.

---

## Engine 1 Highlights (`src/`, `server.py`, `tools/studio.html`)

- **Hybrid Adaptive XY-Cut + Slime Mold Layout Engine ([src/layout_engine.py](src/layout_engine.py)):**
  Fast (~125 ms/page) Python geometry engine with L/U/O scanner-border peeling, safe non-inverted dark-map handling, anisotropic `0°`/`90°` rotated landscape table detection, light-grey shaded table separation, and borderless table column re-aggregation.
- **Book Pre-Read Engine ([src/prereader.py](src/prereader.py)):**
  Scans front Table of Contents, back Glossary, and back Index *before* linear reading to build `book_map.json` (chapters, piecewise `pdf_page ↔ printed_page` anchors, per-page Index topic hints, seed glossary, and authentic `see` / `See also` metanyms).
- **Divide-and-Conquer Small-VLM Cursor ([src/book_cursor.py](src/book_cursor.py)):**
  - Strict split-host Ollama routing: heavy VLMs (`richardyoung/olmocr2:7b-q8`, `gemma4:latest`) on a LAN GPU host with **`think: false`** token discipline and a global `1400px` image safety cap; lightweight 768-d embeddings (`nomic-embed-text:latest`) on `127.0.0.1:11434`.
  - Section/ruling-line slicing + geometric indentation detection (Options A1+A2), header-pinned tall table slicing, Smart Visual Encoders (`artwork` / `diagram → Graphviz DOT` / `map → 3-pass FSM + Recursive Quadtree depth ≤ 2`), and optional text-only **Post-OCR Markdown Polish** with numeric/length/asset fidelity guards.
- **Clean 768-d Vectors + Taxonomy Knowledge Graph ([src/semantic_index.py](src/semantic_index.py)):**
  High-contrast 768-d dense vectors (`Title + Section + Intent + Metanyms + Content`) cleanly separated from typed Knowledge Graph taxonomy edges (`IN_CATEGORY`, `HAS_THEME`, `INDEXED_UNDER`, `CROSS_BOOK_REF`, `REFERENCES`, `SEE_ALSO`) + Reciprocal Rank Fusion (RRF) with FTS5 BM25.
- **Ingestion Studio Web UI ([server.py](server.py) + [tools/studio.html](tools/studio.html)):**
  Interactive dark-mode workbench on `http://localhost:8765` featuring book & chapter runners, per-book **Reference Corpus** selection, interactive canvas editing (`+ New Box`, `Multi-Select`, `Merge`, `Delete`, `Drag-to-Move`, 8 resize handles), deduplicated FIFO Re-Decode Queue + per-page locks, `Polish MD` / `Revert Raw`, 1-click `✓ Verify`, and live 768-d Rule Search.

---

## Quick Start (BYOB — Bring Your Own Books)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place your legally owned PDF manuals in books/ (gitignored)
#    e.g., books/dmg.pdf, books/ph.pdf

# 3. Launch Ingestion Studio Web UI
python server.py
# Open http://localhost:8765

# Or run from CLI:
python -m src.prereader books/dmg.pdf
python -m src.ingest books/dmg.pdf --pages 34-37
python -m src.ingest --query "how much does a sage cost per day"

# 4. Run Automated Regression Tests
python -m unittest discover -s tests -v
```

---

## Repository Structure

* **`src/`** — Core Engine 1 pipeline (`pdf_loader.py`, `layout_engine.py`, `prereader.py`, `book_cursor.py`, `semantic_index.py`, `metanyms.json`, `ingest.py`).
* **`server.py` & `tools/studio.html`** — FastAPI backend & zero-CDN Ingestion Studio web interface.
* **`tests/`** — Copyright-free unit & API regression suite (+ opt-in local BYOB golden page tests).
* **`docs/`** — Engineering [SPEC.md](docs/SPEC.md) (including ADRs & parallelization roadmap), [MANUAL.md](docs/MANUAL.md), and [VERSION_HISTORY.md](docs/VERSION_HISTORY.md).
* **`Experiments/`** — Preserved historical research prototypes (`docling`, `layout_parser`, `mold`, `rescale`, `xycut`, `semantic_graph_visualizer.htm`).

---

## License & Legal Framework (READ BEFORE USE)

This repository is governed by **The Wieser "Cover Your Butt But Keep It Collaborative" License Agreement (C) B. Wieser 2026** (see [license.md](license.md)).

* **"Bring Your Own Books" (BYOB):** This repository contains **zero copyrighted book PDFs, scans, decoded text, or indexed rule databases** (all strictly excluded via `.gitignore`). It operates under the strict assumption that you legally own any material you process locally.
* **No Model Training:** Foundational models are never trained on copyrighted text; local inference is used purely for temporary analytical formatting and indexing on your own hardware.
