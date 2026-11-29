# Technical Specification: D&D Book-to-Knowledge Engine

**Status:** Draft v1.0 (Unsticking Spec)  
**Target Corpus:** AD&D 1e Core Manuals (`dmg.pdf`, `ph.pdf`, `mm.pdf`, `dd.pdf`, `kotbl.pdf`) and arbitrary scanned/image-based tabletop RPG books.  
**End Goal:**
1. Convert image-based books into clean **flowing Markdown + cropped illustrations + structured tables & charts**.
2. Build a **semantic rules map** with **768-dimensional vectors, controlled categories, metanyms, and cross-reference graph edges** so AI agents can learn, retrieve, and adjudicate D&D rules directly from the manuals to run worlds and campaigns.

---

## 1. Design Principles (Lessons from Past Experiments)

1. **Deterministic Geometry First, VLM/LLM Second:** Never ask an 8B VLM to guess bounding boxes or reading order over 60 fragmented nodes. Use deterministic computer vision to build a clean layout tree and only use VLM/LLM for transcription, visual description, and semantic enrichment.
2. **Crop from High-Resolution Originals, Segment at Working Scale:** Run fast geometry at ~600–800px width, then project coordinates back to the **300 DPI original PNG** (`original/dmg-N.png`) before cropping for OCR/VLM. Low-res JPG crops caused the bulk of past OCR hallucinations.
3. **Hybrid XY-Cut + Slime Mold:** Use **Adaptive XY-Cut** (ported faithfully from `xycut.htm` + fixes) for Manhattan layout hierarchy and reading order; use **Slime Mold density/texture metrics** (integral images + connected-component blob stats) to classify blocks (`illustration` vs. `text` vs. `table`) and protect artwork from line erasure or over-splitting.
4. **Orient Before Segmenting:** Detect 90°-rotated landscape table pages *before* XY-Cut runs.
5. **Visual Regression Testing on Golden Pages:** Every parser change is verified automatically against a Golden Page Suite using visual overlays and structural assertions.

---

## 2. Stage 1 Specification: Book-to-Document Pipeline

### 2.1 Pipeline Architecture

```mermaid
flowchart TD
    P0["Input: Single Book PDF (py -m src.ingest books/dmg.pdf)"] --> P0b["0. Built-In PDF -> 300 DPI Page Extractor (pypdfium2 / PyMuPDF)"]
    P0b --> P1["1. Fast Full-Book Geometry Sweep (~30s for 240 pages)<br/>Safe Border Trim + Running Header/Page# + Orientation (0°/90°) + Hybrid XY-Cut & Slime Mold"]
    P1 --> P2["2. Book Pre-Read Pass (TOC, Index, Glossary, Page# Offset)<br/>Builds book_map.json + seed glossary.json for OCR hints"]
    P2 --> P3["3. Stateful Book Cursor (Page 1 -> N)<br/>Tracks Breadcrumb, Open Paragraph, Prev/Next Page Relation, Live Glossary"]
    P3 --> P4["4. Divide-and-Conquer Block Decoding (Small-VLM Safe)<br/>300 DPI Crop (capped <=1280px, tall tables sliced w/ pinned header) + Role Prompt + Glossary Hints"]
    P4 --> P5["5. Multi-Pass Self-Correction & Cross-Page Stitching<br/>Verifies coherence vs cursor + glossary; re-reads ONLY flagged blocks"]
    P5 --> P6["Output: book.md + book.json + tables.json + glossary.json + assets/"]
```

### 2.1.1 Book Pre-Read, Live Glossary, & Stateful Reading Cursor
To prevent small local VLMs (3B–8B via Ollama) from hallucinating or losing context across a 240-page manual:
1. **Zero-Config PDF Ingestion:** Pass a single PDF (`books/dmg.pdf`, `books/ph.pdf`, etc.) to `py -m src.ingest`—no PowerShell wrappers or manual splitting. Uses `pypdfium2` (or `PyMuPDF`) to render 300 DPI pages directly into `workspace/books/<book_id>/pages/`, skipping already-cached pages.
2. **Page-Number & Running-Header Calibration:** Running headers and printed page numbers are **discounted from flowing body prose** on every page, but extracted and stored as structured citation metadata (`printed_page`, `pdf_page`, `running_header`). A linear offset calibrator (`printed_page = pdf_page + offset`) enables exact references like *"DMG p. 33 — Information Discovery Time And Cost Table"*.
3. **Book Pre-Read (`book_map.json` + Seed `glossary.json`):** Before linear page-by-page OCR, the engine reads the front **Table of Contents**, back **Index**, and **Glossary** pages to build:
   * A **Topical Page Map** (`printed_page -> expected chapters, sections, tables, monsters/items`).
   * A **Seed Glossary & Domain Lexicon** (`g.p.`, `A.C.`, `q.v.`, `d%`, `henchmen`, `hirelings`, `Lernaean hydra`, etc.) used as **anti-hallucination OCR hints** for every page.
4. **Divide-and-Conquer Small-VLM Cropping:** Never send a full page image to a small local VLM. Crop each layout block from the 300 DPI PNG, cap its longest edge to `1024–1280px` (preserving readability without blowing VRAM/vision tokens), and for tall rotated/full-page tables (`p-204`), automatically slice into **row-bands with the column header strip pinned to the top of each slice** so every VLM call sees only ~8–12 rows at a time.
5. **Stateful Reading Cursor (`BookCursor`) & Multi-Pass Self-Correction:**
   * Maintains `current_breadcrumb`, `open_sentence_tail`, `prev_page_summary`, `next_page_preview` (from `book_map.json`), `live_glossary` (grows as bold definitions/terms are read), and `pending_cross_refs`.
   * After decoding a block, a lightweight **Verifier** checks for garbled tokens, broken markdown table pipes, empty/truncated outputs, or continuity breaks against the previous block; **only flagged blocks** are re-cropped (tighter padding/upscale) and re-decoded with targeted correction hints.

### 2.2 Stage-by-Stage Algorithmic Requirements

#### Step 1: Safe Scanner-Border & Inversion Preprocessor (Fixes `p-230` Bug)
* **Inversion Detection:** Sample interior pixels (middle 70% of page); if `mean(gray < 110) > 0.55`, invert grayscale for analysis.
* **Edge-Connected Border Removal (Replaces Naive Row-Ratio Crop):**
  * Instead of `xycut.htm`'s `solidBlackCount / pW > 0.35` (which clipped the bottom of `p-230`'s dragon illustration), compute connected components of dark ink (`gray < 85`) **touching the outer 2px image perimeter** (`x=0`, `x=W-1`, `y=0`, `y=H-1`).
  * Only mask/trim components that are **perimeter-connected** AND have high solid-black fill density (>70%) AND narrow border aspect ratio. Interior artwork near the bottom margin is never touched.
* **Edge Sliver Filter:** Discard any leaf block whose width or height is `< 0.8%` of page dimension while touching the outer 2% margin (fixes `p-18` right-edge artifacts).

#### Step 2: Running Header & Page Number Isolation
* Inspect the top `5.5%` band (`y < 0.055 * H`) and bottom `4.5%` band (`y > 0.955 * H`).
* Classify thin, separated elements in these bands as `running_header` (e.g., `HIRELINGS (EXPERT HIRELINGS)`) and `page_number` (e.g., `33`, `204`, `230`).
* Store them in `page.metadata` (`printed_page_number`, `running_headers`) and **exclude them from the main body ROI** before orientation detection and XY-Cut.

#### Step 3: Body Orientation Detection (Fixes `p-204` / Appendix E Bug)
* On the binarized body ROI (excluding running headers/page numbers), compute horizontal projection profile $P_H(y)$ and vertical projection profile $P_V(x)$.
* Measure text-line periodicity / variance ratio:
  * Upright horizontal text lines produce strong high-frequency oscillations (high variance / zero-crossing density) in $P_H(y)$ and smooth bands in $P_V(x)$.
  * 90°-rotated text/tables (like `p-204`) invert this signature: strong line-spacing oscillations appear in $P_V(x)$ while $P_H(y)$ is smooth/banded.
* Confirm rotation direction (`90° CW` vs `90° CCW`, standard AD&D landscape tables read bottom-to-top → rotate **90° clockwise** to make upright) using a fast character-orientation / VLM check on a single strip when the variance ratio crosses threshold.
* Record `body_rotation_deg: 0 | 90 | 270` in page metadata and transform coordinates cleanly.

#### Step 4: Illustration Blob Pre-Masking (Slime Mold Component)
* Using Otsu thresholding + `cv2.integral` + morphological closing (`brush_radius = ~1.2%` of width), identify candidate **illustration regions** characterized by:
  * Large connected ink structures with high local variance, non-uniform stroke widths, and low horizontal text-line periodicity (unlike uniform horizontal text rows).
* Protect verified illustration bounding boxes as **no-cut / no-line-erasure zones** so `extractGlobalLines()` never erases illustration borders (fixes `p-35` cartoon top clipping) and XY-Cut treats each illustration as an atomic leaf block.

#### Step 5: Semantic Line Crawler + Texture Verification (Ported from `xycut.htm`)
* Exact Python + NumPy port of `xycut.htm`'s:
  * `walkHorizontalPattern` / `walkVerticalPattern` with perpendicular thickness ceiling (`maxThickness`).
  * `classifyLineType`: `solid_line`, `dashed_line`, `dotted_line`.
  * Collinear segment merging (`5%` gap snap).
  * `isTextTexture()` stroke-transition rejection (`maxAllowedStrokes = max(12, length / 20)`).
* Skip any pixel inside Step 4's protected illustration masks.
* Record detected structural lines in `global_lines` and erase them from the working XY-Cut mask so table dividers become crisp whitespace dams.

#### Step 6: Adaptive Recursive XY-Cut Tree Builder (Ported from `xycut.htm`)
* Port `sliceRecursive` with adaptive local noise tolerance:
  $$\text{localVNoiseTol} = \text{clamp}(14 / h,\; 0.003,\; 0.035), \quad \text{localHNoiseTol} = \text{clamp}(14 / w,\; 0.003,\; 0.035)$$
* **Page-Level Column Anchor Check (Fixes `p-18` `N40` Split):**
  * At `depth == 0`, prefer a dominant near-center vertical gutter (`0.44 * W <= x <= 0.56 * W`) if one exists across >70% of body height before making asymmetric multi-column splits. This prevents a wide table column inside Col 1 from splitting the entire page into 3 top-level columns.

#### Step 7: Borderless Table Column Re-Aggregation (Fixes `p-18`, `p-34`, `p-35`)
* **Problem:** Borderless RPG tables (e.g., `Dice Score | Character Class | Level Range`) have internal column whitespace wider than `minColThick`, causing XY-Cut to split a single table into 2–4 sibling leaf nodes inside a `vertical_group`.
* **Solution:** Walk every `vertical_group` inside a column (`w < 0.6 * page_width`):
  1. Check if sibling children share strong **vertical Y-overlap** (IoU on Y-axis > `0.65`) and **aligned horizontal ink-row peaks** (correlation of their horizontal projection profiles $P_H(y) > 0.55$).
  2. Check if at least one sibling is narrow/tabular (e.g., dice ranges `01-15`, numbers, short labels, `aspect_ratio < 1.2` or low word-wrap density).
  3. When matched, **merge the sibling group into a single `table` leaf block** covering the union bounding box `[min_x1, min_y1, max_x2, max_y2]`.
  4. If an immediately preceding narrow text leaf (`gap < 1.5 * line_height`) is bold/all-caps or ends with `:` / `TABLE`, attach it as `table_title`.

#### Step 8: Role Classification
Each final block is assigned one strict semantic role:
* `section_header` | `subsection_header` | `paragraph` | `list_block` | `table` | `chart` | `illustration` | `caption` | `footnote` | `sidebar` | `running_header` | `page_number` | `noise`.

#### Step 9: High-Resolution Role-Routed Extraction
* Crop every block from the **300 DPI original PNG** with `16px` white/context padding (upscaling only if `min(w, h) < 120px`).
* **Route by role:**
  * `paragraph` / `header` / `list_block` / `caption` / `footnote`: OCR / VLM transcription (`temperature=0.0`) preserving italics (`*...*`), bold lead-ins (`**Spy:**`), dice notation (`2d6`, `1-4/1-4/3-18`, `d%`), and explicit cross-references (`q.v.`, `See ...`).
  * `table` / `chart`: Dedicated structured table prompt outputting **both** strict Markdown table AND JSON `{title, headers, rows, footnotes, roll_dice}`.
  * `illustration`: Save cropped PNG to `books/<book_id>/assets/<page>_fig<n>.png`; generate structured visual description (`caption`, `subjects`, `scene_description`, `art_tags`).

#### Step 10: Reading Order & Cross-Page Book Assembly
* **Within-Page Reading Order:** Deterministic pre-order traversal of the cleaned XY-Cut tree:
  * `h_group` → sort children top-to-bottom (`y1`).
  * `v_group` → sort children left-to-right (`x1`).
  * Attach `caption` to nearest `illustration`, `footnote` to nearest `table`.
* **Cross-Column & Cross-Page Continuation Stitching:**
  * If the last paragraph of Column 1 does not end in terminal punctuation (`.`, `!`, `?`, `:`) and the first block of Column 2 starts lowercase (or continues mid-sentence), merge them with a soft provenance span (`pages: [33, 34]`) so text flows continuously without breaking rules in half!
  * Same rule across page boundaries (`p-34` Col 2 bottom → `p-35` Col 1 top, skipping running headers and page numbers).
* **Outputs per Book:**
  * `books/<book_id>/book.md` — Clean, human-readable flowing Markdown with embedded `![caption](assets/...)`, Markdown tables, and `<!-- page: N -->` anchors.
  * `books/<book_id>/book.json` — Complete structured document tree with exact page & bounding-box provenance for every block.

---

## 3. Stage 2 Specification: Semantic Rules Graph & 768-d Vector Index

The goal of Stage 2 is to transform `book.json` into a fast, agent-queryable **Rulebook Brain** that allows an AI DM/Player to look up rules, resolve edge cases, and roll on authentic tables without hallucinating.

### 3.1 Semantic Chunking (Rule-Unit Granularity)
Do **not** use blind 500-character sliding windows (which sever tables from their footnotes and rules from their exceptions). Chunk along **semantic boundaries**:
* **Rule Chunk (`rule`):** A complete subsection or mechanic (e.g., `Hirelings > Expert Hirelings > Sages > Rest And Recuperation`), carrying its full section breadcrumb.
* **Table/Chart Chunk (`table` | `chart`):** The full table title + Markdown table + structured JSON rows + attached footnotes + 1-paragraph natural-language summary of *when to roll on this table* (so vector search hits tables from conceptual queries!).
* **Entity Chunk (`entity`):** A self-contained monster entry, spell description, magic item, character class, or hireling profession.
* **Illustration Chunk (`illustration`):** Image path + caption + visual description + linked rule chunk ID.

### 3.2 Canonical Chunk & Index Schema (`SemanticNode`)

```json
{
  "id": "dmg:p34:hirelings:sage_info_discovery",
  "book_id": "dmg",
  "edition": "AD&D 1e",
  "node_type": "table",
  "title": "Information Discovery Time And Cost Table",
  "breadcrumb": ["HIRELINGS (EXPERT HIRELINGS)", "Sages", "Information Discovery"],
  "pages": [33],
  "source_blocks": ["p-34:node_11", "p-34:tbl_2", "p-34:node_16"],
  "categories": ["hirelings_henchmen", "tables_charts", "economy_costs"],
  "metanyms": [
    "sage research time",
    "sage cost per day",
    "asking a sage questions",
    "g.p.",
    "gold pieces",
    "research difficulty"
  ],
  "questions_answered": [
    "How long does it take a sage to answer a general, specific, or exacting question?",
    "How much gold does short-term sage information discovery cost per day?"
  ],
  "content_markdown": "| Question Is | General | Specific | Exacting | G.P. Costs |\n|...|...|...|...|...|",
  "structured_data": {
    "roll_mechanic": "percentile_check",
    "units": {"r.": "rounds", "h.": "hours", "d.": "days"},
    "rows": [
      {"field": "Out Of Fields", "general": "1-6 r.", "specific": "2-24 d.", "exacting": null, "gp_cost": "100/d."},
      {"field": "In Minor Field", "general": "1-4 r.", "specific": "2-20 d.", "exacting": "5-40 d.", "gp_cost": "1,000/d."}
    ]
  },
  "relations": [
    {"type": "PART_OF", "target": "dmg:p34:hirelings:sages"},
    {"type": "REFERENCES", "target": "dmg:p34:hirelings:sage_short_term_employment"},
    {"type": "HAS_FOOTNOTE", "target": "dmg:p34:hirelings:sage_info_discovery_note"}
  ],
  "embedding_model": "nomic-embed-text-v1.5",
  "embedding_dim": 768,
  "embedding": [0.0123, -0.0456, "... (768 floats)"]
}
```

### 3.3 Controlled Category Taxonomy
Every node is tagged with 1–3 top-level categories from a controlled vocabulary:
* `core_mechanics` (dice, turns, rounds, segments, saving throws, ability checks)
* `character_creation` (abilities, races, alignment, starting gold)
* `classes` (fighter, cleric, magic-user, thief, assassin, monk, bard, multi-class)
* `combat` (initiative, surprise, attack matrices, armor class, damage, morale, healing)
* `spells_magic` (spell lists, casting rules, components, psionics)
* `monsters` (stat blocks, monster listings, special attacks/defenses, XP values)
* `treasure_magic_items` (treasure types, potions, scrolls, rings, weapons, artifacts)
* `dungeon_exploration` (doors, traps, secret doors, light, mapping, wandering monsters)
* `wilderness_travel` (hex movement, weather, waterborne adventures, encounters)
* `hirelings_henchmen` (mercenaries, sages, spies, weapon makers, loyalty, followers)
* `strongholds_economy` (castles, construction, costs, taxes, retainers)
* `campaign_dm_advice` (worldbuilding, pacing, spirit of the game, planes)
* `tables_charts` (any rollable or lookup reference table)
* `illustrations` (art assets, diagrams, maps)
* `glossary` (definitions & abbreviations)

### 3.4 Metanym Registry (Domain Synonym & Alias Normalization)
D&D 1e uses idiosyncratic abbreviations and archaic terminology (`g.p.`, `A.C.`, `To Hit A.C. 0`, `q.v.`, `1-6 r.`, `d%`, `M-U`, `HD`, `x.p.`). A shared `metanyms.json` registry maps canonical concepts ↔ aliases ↔ modern/natural-language equivalents:
* `armor_class`: `["AC", "A.C.", "Armor Class", "To Hit A.C. 0", "THAC0", "defense"]`
* `hit_dice`: `["HD", "Hit Dice", "HP", "hit points", "monster level"]`
* `currency_gold`: `["gp", "g.p.", "gold pieces", "gold", "cost", "price", "salary", "pay"]`
* `time_turn`: `["turn", "10 minutes", "dungeon turn", "round", "segment", "r.", "h.", "d."]`
* `morale_loyalty`: `["loyalty", "morale", "henchman loyalty", "desertion", "reaction"]`

During indexing, matched metanyms are attached to each node AND concatenated into the text embedded into the **768-d vector** (`title + breadcrumb + categories + metanyms + questions_answered + summary/text`). During querying, user/agent queries are expanded through the same registry.

### 3.5 768-Dimensional Vector & Graph Storage
* **Embedding Model (768-d, Local & Reproducible):**
  * Primary: `nomic-embed-text` via local Ollama (`768` dims, 8192 token context, supports `search_document:` / `search_query:` prefixes), **OR**
  * Offline Python fallback: `BAAI/bge-base-en-v1.5` or `nomic-ai/nomic-embed-text-v1.5` via `transformers` + `torch` (already installed in local Python 3.14).
* **Storage Backend (Zero-Dependency Local First):**
  * **SQLite (`knowledge/dnd_rules.db`)** storing:
    * `nodes` table (JSON metadata, Markdown, categories, metanyms, source provenance)
    * `nodes_fts` (SQLite **FTS5** full-text BM25 index over text + metanyms)
    * `embeddings` table (`768 × float32` binary blobs → instant vectorized NumPy cosine similarity across 5,000+ rule nodes in <10ms without requiring external DB servers!)
    * `edges` table (`source_id`, `relation_type`, `target_id`, `weight`) exported/loaded directly into **NetworkX** for graph traversal.
  * Can optionally sync into ChromaDB / Qdrant later without changing the schema.

### 3.6 Agent Query & Rules-Learning API
An agent running a campaign queries the knowledge base via a unified tool interface:
1. `search_rules(query, categories=None, books=None, top_k=5, expand_graph=True)`
   * Runs **Reciprocal Rank Fusion (RRF)** combining 768-d dense vector cosine similarity + FTS5 BM25 keyword/metanym match + optional category filter.
   * Automatically follows 1-hop `REFERENCES`, `HAS_TABLE`, `HAS_EXCEPTION`, and `HAS_FOOTNOTE` graph edges so the agent never misses a critical caveat or lookup table!
2. `get_table(table_id)` → returns machine-readable `structured_data` rows ready for dice rolling.
3. `roll_table(table_id, roll_value=None)` → rolls the specified die (`d%`, `2d6`, `d20`) and resolves the exact row + nested table references (e.g., `01-50 -> see HUMANS, TABLE I`).
4. `trace_rule(node_id, depth=2)` → returns the local semantic subgraph (definitions, related tables, cross-book PHB↔DMG↔MM links).

---

## 4. Golden Test Suite & Acceptance Criteria

Every Stage 1 release MUST pass automated checks on these 8 Golden DMG Pages before running full-book batch extraction:

| Page | Test Archetype | Acceptance Criteria |
| :--- | :--- | :--- |
| `p-1` | Full-page color cover art | Detected as 1 full-page `illustration` + cover title metadata; no shredded text boxes. |
| `p-10` | 2-col prose + inline dice illustration row | 2 clean columns, inline dice graphic isolated as `illustration`, continuous prose order. |
| `p-18` | Dense 2-col borderless lookup tables | Strictly 2 top-level columns (no 3-col `N40` split); all 11 tables re-aggregated intact; zero edge slivers. |
| `p-34` | 2-col prose + 2 embedded borderless tables | Running headers & page `33` extracted to metadata; both tables merged intact; continuous reading order. |
| `p-35` | 2-col prose + cartoon + caption + table | Cartoon completely unclipped (no false line erasure); `"This had better work!"` linked as caption; zero OCR hallucinations on `Spy` / `Weapon Maker`. |
| `p-97` | Indented dungeon key + prose | Indented `2. WATER ROOM`, `B.`, `STREAM:`, `POOL:` preserved cleanly with zero merged-word OCR glitches. |
| `p-204` | **90°-rotated landscape monster table** | Body auto-detected as `90°`, rotated upright, extracted as 1 coherent Markdown/JSON table with accurate `hell hound`..`hydra` rows and footnotes. |
| `p-230` | Single-col glossary + Afterword + Darlene art | All glossary items isolated; `AFTERWORD` separated from illustration; **100% of illustration preserved** (bottom signature not clipped). |

---

## 5. Architecture Decision Records (ADRs)

### ADR-001: Split-Host Ollama & `think: false` Token Discipline (2026-11-28)
* **Decision:** Route heavy VLM/OCR/reasoning (`richardyoung/olmocr2:7b-q8`, `gemma4:latest`) exclusively to the LAN GPU server (`http://192.168.0.9:11434`) with `"think": false` enabled by default, while running lightweight 768-d embeddings (`nomic-embed-text:latest`, 260 MB) exclusively on `http://127.0.0.1:11434` (using IPv4 `127.0.0.1` instead of `localhost` to avoid Windows' 2-second IPv6 `::1` fallback timeout).
* **Rationale:** Live benchmarks showed `gemma4:latest` without `think: false` burned all output tokens in hidden reasoning (returning empty strings on page numbers and illustration descriptions, causing `p-42` `IndexError`). Enabling `think: false` delivered a **37× speedup and 99.6% token reduction** on page numbers and `0` thinking chars across full page batches; splitting embeddings to `127.0.0.1` eliminated VRAM contention and dropped warm 768-d search latency to **50–77 ms**.
* **Image Size Safety Net:** All crops sent to VLMs are capped at `800–1280px` longest edge (`hard_max_dim=1400` universal clamp in `pil_to_b64()`), so raw 300 DPI `2400×3200px` scans never overwhelm small 7B–8B models.

### ADR-002: Clean Separation of 768-d Dense Vectors vs. Knowledge Graph Taxonomy (2026-11-28)
* **Decision:** Keep the 768-d `nomic-embed-text` dense vector focused strictly on high-contrast rule semantics (`Title + Section Breadcrumb + Intent + exact Metanyms + Content`). Store controlled **Categories** (`IN_CATEGORY`), **Gameplay Themes** (`HAS_THEME`), **Index Topics** (`INDEXED_UNDER`), and **Cross-Book Citations** (`CROSS_BOOK_REF`) in the SQLite + NetworkX Knowledge Graph and hard-filter columns (`categories_json`, `themes_json`) rather than stuffing broad labels into the embedding vector.
* **Rationale:** Prevents cosine-space hubness/blurring between sibling rules (e.g., `Spy` vs. `Scribe` vs. `Sage`), enables zero-noise hard scoping by category/theme, and lets the taxonomy evolve without re-embedding the corpus.

### ADR-003: Section/Ruling-Line Grouping + Geometric Indentation + Dot-Leader Compression (Options A1 + A2) (2026-11-28)
* **Decision:** For tall prose/TOC blocks (`> 1150px` at 300 DPI) and tall tables (`> 900px`), use **Option A1 + A2**:
  1. **Geometric Line-Indent & Dot-Leader Detector (`detect_crop_indentation_profile`):** Measure each text line's pixel left-margin (`dx / median_line_height` → indent levels `0, 1, 2, 3`) and dot-leader periodicity directly from the OpenCV ink mask before calling the VLM.
  2. **Semantic Group Slicing (Option A1):**
     * *TOC / Outlines:* Prefer slicing immediately above top-level unindented headings (`level == 0`) so a chapter/section title is never orphaned from its indented subsections.
     * *Big Tables:* Detect solid/dashed horizontal ruling lines (`h_proj >= 0.35`) and wide inter-subtable vertical gaps (`>= 14px`) to cut at natural subtable boundaries, pinning the column header strip onto every slice.
  3. **Dot-Leader Compression (Option A2):** When dot-leader lines are detected (e.g., TOC `p-4..p-6` or Index), instruct the VLM to omit long `........` dot runs and output compact nested Markdown lists (`- TITLE (p. 12)`, `  - SUBSECTION (p. 13)`). Also restrict `_detect_ocr_defect()` repetition-loop detection to chunks with `>= 10` alphanumeric characters so dot leaders and table dividers (`|---|`) never trigger false correction retries / VRAM OOM 500s.
* **Alternatives Considered:** Fixed-height blind slicing (orphans headers from subsections); 2D row+column pinning (Option A3 — deferred unless ultra-wide 10+ column matrices require it).

### ADR-004: Recursive Quadtree Map Encoding with Density/Failure Subdivision (Option B1) (2026-11-28)
* **Decision:** Use a 3-pass resilient visual encoder for large maps (`role="map"`), pairing every structured representation with a compressed `.webp` original image:
  1. **Pass 1:** Whole map at `1280px` with raised token budget (`num_predict=3072`, `num_ctx=6144`) and compact FSM JSON (`states` + `transitions` → `graph MapFSM` DOT).
  2. **Pass 2 (Option B1 — Recursive Quadtree, `max_depth=2`):** If Pass 1 truncates or misses room-to-room transitions, slice into 4 overlapping quadrants (`14%` overlap so midline corridors appear in both neighbors), skip uniform/empty tiles (`std < 14`), decode each tile, and **recursively subdivide only dense/failing tiles** up to depth 2 (max 16 tiles), stitching rooms and transitions bottom-up by shared room IDs.
  3. **Pass 3:** Downscaled `960px` ASCII `cell_grid` fallback for unnumbered tactical/wilderness maps.
* **Alternatives Considered:** Fixed `2×2 → 3×3` escalation (Option B3 — wastes calls on sparse regions); Slime-Mold corridor wing decomposition (Option B2 — documented as a future enhancement for sprawling dungeon modules such as `kotbl.pdf`).

### ADR-005: Explicit Per-Book Reference Corpus Selection (2026-11-28)
* **Decision:** Persist cross-book OCR assistance in `workspace/<book_id>/corpus_refs.json` (`GET/PUT /api/books/{book_id}/corpus`, CLI `--ref-books`) and auto-prompt when opening a brand-new book in Ingestion Studio.
* **Rationale:** Allows AD&D 1e manuals (`ph.pdf`, `mm.pdf`, `dd.pdf`, `kotbl.pdf`) to inherit DMG's verified Glossary & Index metanyms from page 1 without polluting unrelated RPG rule systems if non-D&D books are ingested later.

---

## 6. Performance & Parallelization Roadmap (TODO)

All three ingestion stages currently execute sequentially. Because VLM/OCR runs on the LAN GPU host (`192.168.0.9:11434`) while PDF extraction, heuristic layout slicing, and 768-d embeddings run on the local machine (`127.0.0.1:11434`), the following zero-contention parallelization upgrades are queued:

- [ ] **Multi-Threaded Heuristic Layout Sweep (`src/layout_engine.py`, `server.py`):** Run `HybridLayoutEngine.analyze_page()` across a `ThreadPoolExecutor(max_workers=4)` (OpenCV & NumPy release the Python GIL), cutting a 240-page Layout Sweep from ~30s to ~5–7s.
- [ ] **Batched 768-d Embeddings (`src/semantic_index.py`, `src/book_cursor.py`):** Migrate `OllamaClient.embed()` from legacy single-string `/api/embeddings` to Ollama's native batched `/api/embed` endpoint (`32` chunks per HTTP call) for a `5–10×` indexing speedup on `127.0.0.1:11434`.
- [ ] **3-Stage Cross-Host Pipeline (`server.py`, `src/ingest.py`):** Overlap independent hardware during `Decode Range` / `Auto-Run Book`:
  - **Local CPU** pre-extracts & slices **Page `N+1`**, while
  - **LAN GPU (`192.168.0.9`)** decodes **Page `N`**, while
  - **Localhost (`127.0.0.1`)** batches & incrementally upserts **Page `N-1`** into `knowledge/dnd_rules.db` live (no end-of-book indexing stall).
- [ ] **Optional Intra-Page VLM Pipelining (`src/book_cursor.py`):** Pre-crop & base64-encode block `k+1` on CPU while the GPU decodes block `k`; optionally allow configurable `ocr_workers=2` when `OLLAMA_NUM_PARALLEL >= 2` and VRAM headroom permits, always re-assembling results in deterministic `reading_order` before `BookCursor` stitching.
- [ ] **Consolidated Automated Regression Test Suite (`tests/`):** Promote all ad-hoc & scratch verification scripts into a single runnable `py -m unittest` / `pytest` regression suite covering layout golden pages, L/U/O scanner borders, `p-96` non-inversion, `think: false` / alphanumeric repetition checks, A1/A2 indent & dot-leader detection, B1 recursive quadtree stitching, Polish MD safety guards, split-host 768-d + taxonomy graph indexing, and Studio FIFO queue / Playwright UI checks.
