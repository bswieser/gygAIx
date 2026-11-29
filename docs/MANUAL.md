# Operator & Developer Manual

This manual explains how your local environment is configured, how to run the interactive browser tools and the automated headless Chrome visual test harness, and the step-by-step workflow to build and run the unified Book-to-Knowledge pipeline.

---

## 1. Verified Local Environment (`Windows`)

Audited on `2026-11-28`:

| Tool / Runtime | Path / Status | Notes |
| :--- | :--- | :--- |
| **Python 3.14** | `py` (`C:\Users\berni\AppData\Local\Programs\Python\Python314\python.exe`) | Use `py` (not bare `python`, which hits a Windows Store stub). |
| **Installed Python Packages** | `cv2`, `PIL`, `numpy`, `scipy`, `playwright`, `requests`, `networkx`, `docling`, `matplotlib`, `torch`, `transformers`, `ollama`, `sqlite3` | Ready for CV, Playwright Chrome automation, NetworkX graphs, SQLite, and local PyTorch/Transformers embeddings! |
| **Missing (Optional) Packages** | `pymupdf` (`fitz`), `pdf2image` | Only needed when converting new PDFs (`ph.pdf`, `mm.pdf`, `dd.pdf`, `kotbl.pdf`) into PNG pages (`py -m pip install pymupdf`). |
| **Node.js / npm** | `D:\nodejs\node.exe` | Available if needed for JS tooling. |
| **Google Chrome** | `C:\Program Files\Google\Chrome\Application\chrome.exe` | Used directly by Playwright via `channel="chrome"`. |
| **Ollama** | `C:\Users\berni\AppData\Local\Ollama\ollama.exe` | Installed locally (not currently running; remote `192.168.0.9:11434` also offline during audit). Start with `ollama serve` before running VLM/OCR stages. |

---

## 2. Launching the Interactive Book Ingestion Studio (Web UI)

The fastest way to monitor ingestion, inspect page layouts vs. decoded Markdown, re-tag/merge/draw boxes, fix glitches, or auto-run a whole book is the local web studio:

```powershell
py server.py
# Open http://localhost:8765 in Chrome or Edge
```

**What you can do in the Studio (`tools/studio.html`):**
* **Pick any rulebook** (`dmg.pdf`, `ph.pdf`, `mm.pdf`, `dd.pdf`, `kotbl.pdf`) and filter pages (`All`, `Decoded`, `Flagged`, `Verified`, `90°`, `Tables`, `Art`).
* **Run page-by-page, chapter/range (`34-40`), or full-book Auto-Run** with live progress bar, logs, and clean **Stop**.
* **Click any bounding box** to re-tag its role (`paragraph`, `header`, `table`, `illustration`, `caption`, `footnote`, `noise`), adjust reading order (`↑/↓`), **Shift+Click** to merge split boxes, **Draw Box** to add missed blocks, toggle **Force 0°/90°**, and **Re-Decode just that single block** via Ollama (`192.168.0.9:11434`).
* **Edit Markdown/text directly** (locks `human_edited: true` so auto-run won't overwrite your fixes), set `Verified ✓` / `Needs Fix ⚠`, rebuild `book.md` + 768-d vectors, and test live **768-d Rule Search** right in the right pane!

### Other Standalone Tools in `tools/`

1. **`tools/xycut.htm`** — *Ultimate Recursive XY-Cut Parser* (the original JS layout prototype).
2. **`tools/semantic_graph_visualizer.html`** — Legacy reading-order visualizer.
*(Legacy `doclingview.htm` and Docling scripts have been moved to `archive/docling/`.)*

---

## 3. Running Headless Chrome Visual Tests

To experiment rapidly and verify layout accuracy visually across the Golden Page Suite without manually clicking in the browser, run the Playwright headless Chrome harness:

```powershell
# Run default Golden Pages (p-18, p-34, p-35, p-204, p-230) against tools/xycut.htm
py tools\test_xycut_headless.py

# Run specific DMG page numbers
py tools\test_xycut_headless.py --pages 1 10 18 34 35 97 204 230

# Test a different HTML prototype and save to a custom output folder
py tools\test_xycut_headless.py --html tools\xycut.htm --out docs\diagnostics --pages 34 204 230
```

**What it outputs for every page:**
* `xycut_p-<N>.jpg` — Full rendered canvas showing semantic lines (rose/yellow/purple), separation dams (cyan/indigo), structural groups (amber dashed), and numbered leaf blocks (`N1`, `N2`, ...).
* `xycut_p-<N>.json` — Complete exported layout tree JSON (`page_metadata`, `layout_tree`, `global_lines`, `content_blocks`, `structural_groups`).
* Console summary of leaf counts, structural groups, and detected global lines.

> **Tip:** External CDN requests (`tailwindcss.com`, Google Fonts) are automatically blocked inside the headless runner so tests execute cleanly offline in ~3 seconds per page.

---

## 4. Recommended Implementation Roadmap (Getting Unstuck)

Follow this exact build order so each piece is verified visually before moving on:

### Phase 1 — Unified Python Layout Engine (`src/layout_engine.py`)
1. Port `tools/xycut.htm` 1:1 into clean, vectorized Python (`cv2` + `numpy`)—fixing the gaps that broke `splitterpy.txt`.
2. Add the **4 Spec fixes** proven by our headless Chrome audit:
   * Edge-connected perimeter border removal (fixes `p-230` bottom illustration clipping).
   * Body orientation detector (`0°` vs `90°` CW rotation, fixes `p-204` rotated tables).
   * Slime-Mold illustration pre-masking (protects `p-35` cartoon from false line erasure & boxes artwork cleanly).
   * Borderless table column re-aggregation + center-gutter anchor (fixes `p-18`, `p-34`, `p-35` split tables).
3. Run automated visual comparison on all 8 Golden Pages (`p-1`, `p-10`, `p-18`, `p-34`, `p-35`, `p-97`, `p-204`, `p-230`) and inspect rendered overlays.

### Phase 2 — High-Res Extraction & Book Assembly (`src/extractor.py`, `src/book_assembler.py`)
1. Start Ollama (`ollama serve`) or connect to your LAN Ollama host (`gemma4` / `qwen3-vl:8b` / `minicpm-v`).
2. Crop blocks from **300 DPI `original/dmg-*.png`** (not the low-res `p-*.jpg`).
3. Extract prose, structured tables/charts, and artwork descriptions; stitch sentences across columns and page boundaries into `books/dmg/book.md` and `books/dmg/book.json`.
4. Verify end-to-end quality on the 8 Golden Pages, then batch-process all 240 pages of the DMG (and convert `ph.pdf` / `mm.pdf` via PyMuPDF).

### Phase 3 — Semantic Rules Graph & 768-d Vector Store (`src/indexer.py`, `src/query_engine.py`)
1. Chunk `book.json` into `Rule`, `Table`, `Entity`, and `Illustration` nodes.
2. Tag with controlled categories + expand with `metanyms.json` + extract explicit cross-references (`q.v.`, `See ... TABLE`) into NetworkX/SQLite graph edges.
3. Compute **768-d embeddings** (`nomic-embed-text` via Ollama or local `BAAI/bge-base-en-v1.5` via PyTorch/Transformers) and store in `knowledge/dnd_rules.db` (SQLite + FTS5 + float32 vectors).
4. Expose `search_rules()`, `get_table()`, `roll_table()`, and `trace_rule()` as tools for your D&D DM/Player agents!

---

## 5. Troubleshooting

* **`python` prints nothing or opens Microsoft Store:** Always invoke Python via `py` on this machine.
* **Playwright fails to find Chromium:** Pass `channel="chrome"` (already configured in `tools/test_xycut_headless.py`) to use your system Google Chrome install.
* **Ollama connection refused:** Run `ollama serve` locally, or verify the LAN IP (`192.168.0.9:11434`) is reachable via `Invoke-RestMethod http://192.168.0.9:11434/api/tags`.
* **VLM outputs empty strings or loops on small crops:** Ensure crops come from `original/dmg-*.png` (high DPI), apply `>=16px` white padding, and set `temperature=0.0` + `repeat_penalty=1.05`.
