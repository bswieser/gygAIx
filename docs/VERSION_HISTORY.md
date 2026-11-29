# Version History & Experiment Audit

This document maps the chronological history of every experiment in `D:\D-and-D` (from **2026-06-27** through **2026-08-04**) using file timestamps and source code inspection, documents what worked versus where each approach broke down, and records empirical findings from running headless Chrome tests on the final JS parser.

---

## Executive Summary: What Happened & Why It Got Stuck

1. **Docling failed on 1979 AD&D 1e scans** — OCR dropped spaces (`isremarkable only in thatif`), hallucinated CJK characters on rotated tables, and mangled multi-column borderless tables (`dmg-201`, `dmg-97`).
2. **Browser JS/HTML XY-Cut (`xycut.htm`) evolved rapidly and got ~85–90% of page decomposition right** — adding auto-inversion, scanner-border cropping, semantic line crawling (`solid`/`dashed`/`dotted`), text-texture rejection, and adaptive local noise thresholding.
3. **The JS → Python port was incomplete** — `splitterpy.txt` (ported on July 15) only ported the basic alternating projection slicer and **omitted** border cropping, global line crawling/erasure, texture verification, adaptive thresholding, and tree JSON export.
4. **The "Slime Mold" density tessellation engine (`sgtrtgg.txt`, `whot.ipynb`) was invented as an alternative** — great for ink-density classification and blob/image intuition, but its collision-expansion physics created Voronoi-style patchwork boxes that shredded single-column text (`p-230`) and sideways tables (`p-204`), and merged adjacent text with artwork.
5. **Multi-pass local VLM/LLM pipelines (`workingpreprocesspy` → `sport` → `morispy`)** attempted to repair bad geometric boxes with Ollama (`qwen3-vl:8b` / `gemma4`), but feeding fragmented or low-res (`p-N.jpg`) crops caused OCR hallucinations, empty extractions, and mis-ordered columns.
6. **Three unaddressed document edge cases** repeatedly broke every prototype:
   * **90°-rotated landscape tables** (e.g., Appendix E Monster Listings like `p-204`).
   * **Borderless multi-column tables inside a column** (e.g., `p-18`, `p-34`, `p-35`), which XY-Cut splits vertically into column strips.
   * **Heavy bottom artwork triggering scanner-border cropping** (e.g., `p-230`'s Darlene illustration lost its bottom 10%).

---

## Chronological Timeline

### Era 1: Source Acquisition & Docling Baseline (`2026-06-27` – `2026-07-12`)

| Date / Time | File(s) | Description & Findings |
| :--- | :--- | :--- |
| **2026-06-27 11:04–12:38** | `ph.pdf`, `dmg.pdf`, `mm.pdf`, `dd.pdf` | Core AD&D 1e rulebook PDFs added (`kotbl.pdf` added `2026-07-07`). |
| **2026-06-27 12:45** | `dmg/p-*/original/dmg-*.png` | All 240 pages of the DMG rendered to high-resolution PNGs (~1.0–1.8 MB/page). |
| **2026-06-27 – 07-04** | `dmg/runner.ps1`, `dmg/p-*/docling/dmg-*.json`, `dmg-97.md` | Batch Docling extraction with `DOCLING_CORE_MAX_IMAGE_DECODED_SIZE=524288000`. Output (`dmg-97.md`) suffered severe merged-word OCR errors and missed layout cues. |
| **2026-06-29 11:54** | `doclingview.htm` | Interactive HTML viewer built to inspect `DoclingDocument` JSONs and recover detached base64 images. |
| **2026-07-04 – 07-11** | `dmg-18_enriched.json`, `dmg-18_augmented-bak.md`, `dmg-201_enriched.json`, `dmg-201_augmented.md`, `qwen3vl-p201.md` | Attempted to repair Docling output with Ollama (`gemma4`) and tested direct VLM table extraction (`qwen3vl-p201.md`). Direct VLM looked cleaner visually but **hallucinated monster stats** when the table was sideways/low-res (e.g., invented `goblin`, `weed`, `elf`, `air` rows and misread damage/XP values). |
| **2026-07-12 08:51** | `demo_json.txt` | First clean target schema draft combining `page_id`, `metadata`, `text_block`, `image` (with `local_path` + description), and `table` (Markdown). |

---

### Era 2: Browser JS/HTML Recursive XY-Cut Evolution (`2026-07-14` – `2026-07-20`)

An intensive 7-day sprint of 15 browser-based visual layout parser iterations (`14:34` July 14 → `15:32` July 20):

| Date / Time | File | Key Algorithm Changes |
| :--- | :--- | :--- |
| **2026-07-14 14:34** | `recursive_venetian_analyzer.html` | **v1 — True Recursive XY-Cut:** Downscales to `500px` width, fixed ink threshold (`gray < 235`), `trimRegion`, `findAllGaps` projection profiles, vertical-first then horizontal fallback cuts, `hierarchicalDams` visualization. |
| **2026-07-14 14:50** | `recursive_venetian_analyzer2.html` | **v2 — Adaptive Preprocessors:** Added `runAutoPreprocessors()` to detect inverted dark-mode pages (`darkCount / samples > 0.55`) and strip black scanner borders (`cropTop/Bottom/Left/Right` up to 15% from edges). |
| **2026-07-14 15:06** | `recursive_venetian_analyzer3.html` *(+ `.txtl` copy)* | **v3 — Structural Layout Tree:** Switched from `sliceRecursive` to `sliceAlternating`, added `intermediateGroups` (`vertical_group` / `horizontal_group`), `parentId` links, and `serializeTreeNode` JSON export. |
| **2026-07-14 23:06** | `recursive_xy_cut_parser_v4.html` | **v4 — Morphological Line Erasure:** First attempt to detect and erase ruling lines so they act as clean XY-Cut dams. |
| **2026-07-14 23:15–23:31** | `v4-1.html`, `v4-3.html`, `v4-4.html` | Added `extractGlobalLines()` with horizontal/vertical run scanning, collinear merging, and `hasSolidCore()` (requiring >=75% continuous 1px spine fill to avoid erasing text). |
| **2026-07-14 23:36** | `recursive_xy_cut_parser_v4-5.html` | **Key Breakthrough — `isTextTexture()`:** Added white-to-black stroke transition counter (`maxAllowedStrokes = max(12, length / 20)`) to prevent tightly packed text lines from being misclassified as horizontal rules. |
| **2026-07-14 23:42** | `recursive_xy_cut_parser_v4-6.html` | Replaced run-length scanner with perpendicular ink thickness probing (`getHThickness`, `getVThickness`). |
| **2026-07-14 23:52** | `recursive_xy_cut_parser_v5.html` | **v5 — Ray-Casting Line Crawler:** Introduced `walkHorizontalLine` / `walkVerticalLine` with momentum (`gapEnergy`) and ±2px vertical jitter tolerance to trace slightly skewed scanned lines. |
| **2026-07-14 23:57** | `frack.htm` | Minimal standalone sandbox isolating a "Strict-Brush" thickness-consistency line walker (`walkLine`). |
| **2026-07-15 07:32–08:01** | `splitto.html`, `splitto1.htm` | **v6 (Strict Brush):** Integrated `getVBrushExact` / `getHBrushExact` and `walkStrictHorizontal` / `walkStrictVertical` into the full XY-Cut parser UI. |
| **2026-07-15 11:24** | `splitto3.htm` | **v6 (Semantic Pattern Lines):** Added `walkHorizontalPattern` / `walkVerticalPattern` and `classifyLineType()` distinguishing `solid_line`, `dashed_line`, and `dotted_line`, plus 15px margin exclusion and 5% collinear snapping. |
| **2026-07-20 15:32** | **`xycut.htm`** *(Current JS Champion)* | **Ultimate Recursive XY-Cut Parser:** Unified the three best JS innovations: **(1)** Semantic Strict-Brush Crawler (`splitto3`), **(2)** `isTextTexture()` stroke filter (`v4-5`), and **(3)** **Adaptive Local XY-Cut Thresholding** (`localVNoiseTol = clamp(14 / h, 0.003, 0.035)`). |

---

### Era 3: Incomplete Python Port & Batch XY-Cut Extraction (`2026-07-15`)

| Date / Time | File(s) | Description & Findings |
| :--- | :--- | :--- |
| **2026-07-15 11:34–11:57** | `splitterpy.txt`, `turdnippy.txt` *(identical)* | Minimal Python port of `RecursiveSegmenter`. **Lost** `runAutoPreprocessors()` border cropping, `extractGlobalLines()`, `isTextTexture()`, adaptive noise thresholding, and JSON saving. |
| **2026-07-15 12:05** | `dmg/p-*/layout_tree_p-*.json` | Batch XY-Cut output generated for all **240 DMG pages** (including `global_lines`, `layout_tree`, `content_blocks`, `structural_groups`). |
| **2026-07-15 15:33** | `noipy.txt` | Docling-to-Augmented-Markdown converter with Ollama OCR repair, multi-column table collapsing (`collapse_multicol_table`), and YAML semantic frontmatter (`questions_answered`, `page_topic`, `sequential_relation`). |

---

### Era 4: Multi-Pass Local VLM/LLM Semantic Graphing (`2026-07-16` – `2026-07-27`)

Experiments feeding `layout_tree_p-*.json` + `p-*.jpg` to a local LAN Ollama server (`192.168.0.9:11434`, `qwen3-vl:8b` and `gemma4`) on test pages `p-34` and `p-35`:

| Date / Time | File(s) | Pipeline Architecture & Findings |
| :--- | :--- | :--- |
| **2026-07-16 11:19** | `semantic_graph_visualizer.html` | Interactive HTML canvas overlay for inspecting numbered reading-order graphs and bezier sequence arrows on `p-34`. |
| **2026-07-16 11:22–11:30** | `interesting_output.txt`, `nurplpy.txt` | Single-pass `qwen3-vl:8b` JSON-enforced reading order call; prone to truncation/loops. |
| **2026-07-16 23:30** | `workingpreprocesspy.txt` | **2-Agent Split:** `qwen3-vl:8b` produces plain-text visual triage → `gemma4` builds strict JSON `semantic_graph`. |
| **2026-07-17 10:14–11:08** | `wigg.txt`, `another.txt`, `kindaworks.txt`, `output.txt` | Added **Phase 2/3 Micro-Crop OCR** with 15px padding and `repeat_penalty=1.05`. Produced `dmg/p-34/final_semantic_document_p-34.json` (good prose quality on large blocks, but some empty crops). |
| **2026-07-26 12:17** | `sport.txt` | **4-Phase Unified `gemma4` Pipeline:** Visual Triage → Role-Routed Dynamic OCR (Art Historian / Table Markdown / Text OCR prompts) → PSV (`|`) Linguistic Reading-Order Graph → Flattened Markdown. Replaced fragile JSON with pipe-separated values (PSV). |
| **2026-07-27 21:02** | `morispy.txt` | **5-Phase Pipeline:** Added Mini-CoT 5-word visual justification in Phase 1 + Spatial Clustering in Phase 2 *before* cropping in Phase 3 to reduce fragment count. Output on `p-35` (`final_flattened_document_p-35.md`) still hallucinated text (`Scouts` instead of `Spy`, garbled `Wagon Master` instead of `Weapon Maker`) because merged crops were low-res (`745×1024`) and over-grouped. |

---

### Era 5: "Slime Mold" Density Tessellation Engine (`2026-07-26` – `2026-08-04`)

| Date / Time | File(s) | Description & Findings |
| :--- | :--- | :--- |
| **2026-07-26 20:01** | `sgtrtgg.txt` | Python `DensityEngine` + `BayesModelState` + `run_physics_loop`: Otsu binarization → OpenCV `integral` image → box-filter local ink density (`BRUSH_RADIUS=8`, `DENSITY_TARGET=0.15`) → connected-component "atomic molds" → physics expansion until collision → Bayesian merge strategy (`Aggressive` / `Standard` / `Light`). *(Note: `run_physics_loop` only expanded Left/Right, missing Top/Bottom.)* |
| **2026-07-27 13:59** | `dmg/mold-book-metadata.json`, `dmg/p-*/mold_layout_p-*.json` | Full-book Slime Mold run across all **240 DMG pages** (with 16×16 density profiles and Bayesian priors persisted). |
| **2026-07-27 – 07-31** | `dmg/p-204/agentic_refined_p-204.json`, `serialized_flow_p-204.md`, `dmg/p-230/validation_report_p-230.md`, `dmg/p-35/semantic_diagnostics_p-35.json` | Agentic recombination & visual validation tests on Slime Mold outputs. Revealed severe over-fragmentation on `p-204` (163 pre-merge atoms → chaotic Voronoi tiles) and merged text+artwork on `p-230`. |
| **2026-08-04 12:52** | `whot.ipynb` | Frugal local Colab/Jupyter prototype combining `strategy_mold_engine` (full 4-way expansion), `strategy_xy_cut`, Ollama `minicpm-v` OCR, and `llama3.2` recombination. *(Contains a Python typo `def init` instead of `def __init__` on `Region`.)* |

---

## Headless Chrome Visual Benchmark of `xycut.htm` (Verified 2026-11-28)

Running `xycut.htm` via headless Chrome (Playwright) against 5 representative DMG pages proved **what already works** and **the exact 4 failure modes we must fix**:

| Page | Layout Archetype | `xycut.htm` Result | What Worked | Exact Failure Mode(s) Found |
| :--- | :--- | :--- | :--- | :--- |
| **`p-34`** | 2-col prose + 2 embedded borderless tables | 23 blocks, 5 groups | Clean center gutter, every prose paragraph & header isolated cleanly. | Borderless tables inside Col 1 split vertically into column strips (`N7\|N8`, `N13\|N14\|N15`). |
| **`p-35`** | 2-col prose + cartoon + caption + table | 24 blocks, 5 groups, 1 line | Clean 2-col split, isolated cartoon (`N8`) AND caption (`N9`: *"This had better work!"*). | Top edge of cartoon clipped by 1 false `global_line`; tiny stray speck box (`N7`); borderless sword table split (`N18\|N19`). |
| **`p-18`** | Dense 2-col page of 11 borderless lookup tables | 73 blocks, 22 groups | Separated left/right columns and table titles cleanly. | Wide table (`DEMI-HUMANS, TABLE II`) caused a 3-way vertical split (`Number` column split out as `N40`); every borderless table shattered into column strips; right-edge scan noise slivers. |
| **`p-204`** | **90°-rotated landscape** monster stat table (Appendix E) | 80 blocks, 17 groups, 11 lines | Isolated upright running headers (`N3`, `N4`). | **No orientation detection:** sideways text triggered false `dotted_line` detection (`N11`, `N98`) and shattered the table into 80 unreadable fragments. |
| **`p-230`** | Single-col glossary + centered Afterword + giant illustration | 13 blocks, 2 groups | **Dramatically outperformed Slime Mold:** isolated every glossary entry (`N5..N12`), `AFTERWORD` (`N13`), Afterword paragraph (`N14`), and illustration (`N15`). | **Border-trim bug:** `runAutoPreprocessors()` (`solidBlackCount / pW > 0.35` in bottom 15%) mistook the dense black horizon/grass of Darlene's illustration for a black scanner border and cropped off the bottom 10% (signature + page number). |

Visual overlay captures are saved in [docs/diagnostics/](diagnostics/).

---

### Era 6: Unified Hybrid Pipeline, Book Pre-Reader, & Ingestion Studio v2 (`2026-11-28`)

| Date | Component(s) | Milestone & Verified Results |
| :--- | :--- | :--- |
| **2026-11-28** | `src/pdf_loader.py`, `src/layout_engine.py` | Unified Python Hybrid Adaptive XY-Cut + Slime Mold engine (~125 ms/page). Passed all 8 Golden DMG Pages (`1221ms`), added anisotropic `0°`/`90°` table rotation detection (`p-204`), shaded-table separation (`ph.pdf p-20`), safe non-inverted dark-map handling (`p-96`), and L/U/O-shaped perimeter scanner-border cleanup (reduced surviving borders across all 240 DMG pages from **25 → 0**, fixing `p-37` from 1 collapsed block to 27 crisp blocks). |
| **2026-11-28** | `src/prereader.py` | Built Book Pre-Read Engine (`book_map.json`): 1-column full-width TOC slicing, 2-column Glossary & semicolon-aware DMG/PHB Index parsing, and piecewise page-anchor calibration (15/15 exact DMG anchors capturing the mid-book `-1 → 0` offset shift, 29 chapters, 94 seed glossary terms, 194 indexed pages, 15 authentic `see` metanyms). |
| **2026-11-28** | `src/book_cursor.py` | Enabled `think: false` token discipline (37× faster page-number reads, `0` thinking chars), global `hard_max_dim=1400` image cap, Smart Visual Encoders (`artwork` / `diagram` → Graphviz DOT / `map` → 3-pass FSM + **Option B1 Recursive Quadtree** depth ≤ 2, verified on `p-96` Sample Dungeon: 39 states + 42 transitions), and **Options A1 + A2** (section/ruling-line grouping, geometric indentation detection, dot-leader omission, and alphanumeric-only repetition detection). |
| **2026-11-28** | `src/semantic_index.py`, `src/metanyms.json` | Strict split-host routing (`192.168.0.9` for VLMs, `127.0.0.1:11434` for 768-d `nomic-embed-text`, warm search **50–77 ms**), inline sub-topic chunking, and clean separation of 768-d vectors from Taxonomy Graph edges (`IN_CATEGORY`, `HAS_THEME`, `INDEXED_UNDER`, `CROSS_BOOK_REF`). |
| **2026-11-28** | `server.py`, `tools/studio.html` | Ingestion Studio v2 (`http://localhost:8765`): dual-host status pills, Pre-Read & 29-chapter runner, Reference Corpus per-book selector modal, `+ New Box` / `Multi-Select` / `Merge` / `Delete` / `Drag-to-Move` / 8 resize handles, layout-dirty auto re-OCR, `Force` range option, indented outline/table rendering, 1-click `✓ Verify` (`V`), and per-page batch error isolation. |
