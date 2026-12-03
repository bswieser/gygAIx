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

### ADR-006: Maps Are Game Boards — Orthogonal Topology × Representation × Usage-Intent Abstraction (2026-11-29)
* **Decision:** Generalize `role="map"` into a game-agnostic **`GameBoard` (`BoardSpec v1`)** abstraction built on **three orthogonal axes** so the same ingestion studio and downstream engines handle RPG dungeons, overland hexes, polygon wargames (*Wizard's Quest*, *Risk*), perimeter tracks (*Monopoly*), hybrid corridor-and-room boards (*Clue*), route networks (*Ticket to Ride*, *Pandemic*), modular tile boards (*Catan*, *Carcassonne*), and even boardless social rings (*Duck-Duck-Goose*):
  1. **Board Type / Topology (`topology`):** *How space is geometrically partitioned* — `square_grid`, `hex_grid`, `polygon_regions`, `track` (`perimeter_rect` | `ring` | `linear` | `serpentine` | `branching` | `radial_spokes`), `point_to_point`, or `hybrid_composite` (2+ layers on one shared coordinate frame).
  2. **Representation (`layers` + `graph`):** *How the board is encoded so consumers can BOTH navigate AND re-draw it purely from JSON without re-interpreting the source image:*
     * **Layer 1 — Spatial Geometry:** Lossless sparse floor rectangles (`floor_rects`), multi-terrain RLE, normalized territory polygons (`poly: [[x,y],...]`), axial `(q, r)` hexes + vertices/edges, ordered track spaces, or positioned route polylines + `portals[]` + `zones[]`.
     * **Layer 2 — Universal Navigation & Rules Graph:** Uniform `nodes[]` + `edges[]` (typed crossings: `step`, `door`, `secret_door`, `bridge`, `tunnel`, `chute`, `ladder`, `route`, `jump`) + automated symmetry/connectivity validation (`u ∈ adj[v] ⇔ v ∈ adj[u]`).
  3. **Usage Intent (`usage_intent`):** *How a player, AI controller, or Dungeon Master actually uses the board* — `tactical_combat`, `exploration_fog`, `area_control`, `track_progression`, `network_routing`, `placement_tiling`, `narrative_reference`, or `social_ring`. Separating **intent** from **topology** lets the same `square_grid` serve `tactical_combat` + `exploration_fog` (DMG `p-96` dungeon, *Strategic Conquest*) or `placement_tiling` (*Scrabble*, *Go*), while a `track` serves `track_progression` (*Monopoly*) or `social_ring` (*Duck-Duck-Goose*).
* **Current Baseline Implemented:** `src/map_grid_extractor.py` + `src/book_cursor.py` already implement the **`square_grid`** vertical slice (OpenCV 1D-autocorrelation grid pitch + sparse `floor_rects` + coordinate-ruled VLM room/portal anchoring + BFS corridor distances + pure-JSON SVG **`Test Redraw`** side-by-side QA in Studio, verified live on DMG `p-96`).

### ADR-007: Proposal-Driven Page Rationalization Agent (LLM Semantics + OpenCV Geometry + Human Confirm) (2026-11-29)
* **Decision:** Implement a safe, human-in-the-loop **Rationalization Agent** (`src/rationalizer.py`, `POST /api/books/{id}/page/{p}/rationalize` & `/rationalize/apply`) that evaluates decoded pages (*"does this layout, reading order, and Markdown make sense?"*) and proposes confirmable layout/OCR patches rather than blindly auto-mutating layouts:
  1. **Strict Separation of Responsibilities:** Small 8B VLMs (`gemma4:latest`, `think=False`, ~3–5s) are used strictly for **semantic judgment** (mid-sentence reading-order breaks, misclassified `running_header`/`header`/`table`/`illustration` roles, fragmented/glued boxes, garbled OCR), while **OpenCV** supplies **100% pixel-exact geometry** (uncovered-ink candidate bboxes outside existing boxes, and whitespace-gutter snapping for `split` ops — never letting an 8B model invent raw pixel coordinates).
  2. **Human-in-the-Loop Proposal & Triage:** When real defects are detected, unreviewed pages are automatically flagged **`Needs Fix`** (`flagged`, never overriding human-`verified` pages) and rendered in Studio's interactive **Proposal Card** with per-fix checkboxes and canvas hover highlighting.
  3. **Incremental Re-OCR Coupling:** Clicking **`Apply Selected & Decode Changed`** applies only the user-checked deterministic patches (`retag`, `reorder`, `merge`, gutter-snapped `split`, `add_box`, `delete`, `reocr`) and immediately triggers incremental **`Decode Changed`** (`only_changed=True`) so only newly added or extent/intent-modified blocks are re-OCR'd.
* **Future Enhancement (TODO):** Batch **Whole-Book Rationalize Sweep** job mode in Studio to audit all unverified decoded pages in a book and auto-flag only the pages needing human review.

### ADR-008: Dual-Speed Retrieval — Fast 768-d Leaf Lane + Book-Role-Aware Map-Reduce Pyramid (2026-11-29)
* **Decision:** Keep Stage 2's flat 768-d chunk vectors (`Level 0`: `rule`, `table`, `entity`, `map`, `glossary_term`) untouched as the **Fast Lane (~50–80 ms)** for specific rule/table lookups, and layer a **3-tier Map-Reduce Summary Pyramid (`Levels 1–3`) + Cross-Book Library Catalog (`Level 4`)** directly inside `knowledge/dnd_rules.db` connected via `SUMMARIZES` graph edges.
* **Book-Role Awareness (`book_role`):** Every book declares its archetype (`core_rules`, `adventure_module`, `bestiary`, `setting_supplement`, `board_card_game`) so Map-Reduce prompts extract domain-appropriate metadata (*mechanics/edge-cases/tables* for core rulebooks vs. *plot hooks/dungeon levels/factions/NPCs/traps/maps* for modules like `B4`, `S1`, `S3`, `X1`, `KotB`), feeding a unified **`knowledge/library_catalog.json`** bookshelf index for the AI DM.
* **Rationale:** Flat top-K vector search excels at needle-in-a-haystack rule lookups but fails at broad subsystem synthesis, DM system-prompt orientation, cross-book reconciliation, and macro adventure-module navigation. Adding embedded Level 1–3 summary nodes with explicit `drill_down_ids[]` gives the AI DM instant high-level orientation AND 1-hop drill-down into verbatim Level 0 rules and rollable tables without sacrificing Fast Lane speed.

### ADR-009: Deterministic Pageless Manual Compositor, Deep-Link Citations & 2D/3D Graph Explorers (2026-11-29)
* **Decision:**
  1. **98% Copy-Paste Pageless Manual (`src/book_compositor.py`):** Reorganize verified book pages into a web/reading-friendly **multi-file chapter Markdown manual** (`manual/chapters/*.md` + `README.md` + `tables.md` + `glossary.md` + `maps.md` + optional single-file `book_pageless.md`) using deterministic cross-page prose/table stitching, active-asset selection, and clickable cross-reference resolution — **never** asking an LLM to rewrite rulebook prose.
  2. **Unified Citation & Media Push Registry (`citation_registry.json`):** Bind every section, table, map, and illustration to one canonical URI (`gygaix://<book>/<chapter>/<slug>`) so the AI DM can deep-link players directly into generated Markdown sections or push standalone images (`assets/*.webp`, `.svg` maps) and narrative snippets to players' mobile/tablet/web devices. *(Section-level spoiler/player-safe handout filtering is deferred to a future phase, with an optional `audience` field reserved in the schema.)*
  3. **2D & 3D Interactive Graph Explorers (`tools/`):** Expose alternate UI pages in Studio for visually navigating concepts, categories, gameplay themes, metanyms, Map-Reduce hierarchy, and cross-book links using toggleable **Straight/Hierarchical DAG** and **Force-Directed ("Tension")** layouts in 2D and WebGL 3D.

---

## 6. Performance & Parallelization Roadmap (TODO)

All three ingestion stages currently execute sequentially. Because VLM/OCR runs on the LAN GPU host (`192.168.0.9:11434`) while PDF extraction, heuristic layout slicing, and 768-d embeddings run on the local machine (`127.0.0.1:11434`), the following zero-contention parallelization upgrades are queued:

- [x] **Ambient Background CPU Layout Worker (`server.py`, `tools/studio.html`):** Low-priority background thread runs `HybridLayoutEngine` on unprocessed `RAW` pages whenever Studio is idle, yielding automatically during foreground jobs or user interaction.
- [ ] **Multi-Threaded Heuristic Layout Sweep (`src/layout_engine.py`, `server.py`):** Run `HybridLayoutEngine.analyze_page()` across a `ThreadPoolExecutor(max_workers=4)` (OpenCV & NumPy release the Python GIL), cutting a 240-page Layout Sweep from ~30s to ~5–7s.
- [ ] **Batched 768-d Embeddings (`src/semantic_index.py`, `src/book_cursor.py`):** Migrate `OllamaClient.embed()` from legacy single-string `/api/embeddings` to Ollama's native batched `/api/embed` endpoint (`32` chunks per HTTP call) for a `5–10×` indexing speedup on `127.0.0.1:11434`.
- [ ] **3-Stage Cross-Host Pipeline (`server.py`, `src/ingest.py`):** Overlap independent hardware during `Decode Range` / `Auto-Run Book`:
  - **Local CPU** pre-extracts & slices **Page `N+1`**, while
  - **LAN GPU (`192.168.0.9`)** decodes **Page `N`**, while
  - **Localhost (`127.0.0.1`)** batches & incrementally upserts **Page `N-1`** into `knowledge/dnd_rules.db` live (no end-of-book indexing stall).
- [ ] **Optional Intra-Page VLM Pipelining (`src/book_cursor.py`):** Pre-crop & base64-encode block `k+1` on CPU while the GPU decodes block `k`; optionally allow configurable `ocr_workers=2` when `OLLAMA_NUM_PARALLEL >= 2` and VRAM headroom permits, always re-assembling results in deterministic `reading_order` before `BookCursor` stitching.
- [x] **Consolidated Automated Regression Test Suite (`tests/`):** 25 runnable `py -m unittest` regression tests covering layout golden pages, L/U/O scanner borders, `p-96` non-inversion, `think: false` / alphanumeric repetition checks, A1/A2 indent & dot-leader detection, B1 recursive quadtree stitching, Polish MD safety guards, split-host 768-d + taxonomy graph indexing, atomic review-state locking, ambient layout yielding, approved asset variants, and hybrid grid+FSM map redraw.

---

## 7. Universal Game Board & Card Decomposition Roadmap (TODO)

Guided by **ADR-006** (treating every RPG map as a specialized `GameBoard` characterized by orthogonal **`topology` × `representation` × `usage_intent`**):

### Phase 1 — Unified `BoardSpec v1` & `CardDeckSpec v1` Core (`src/board_spec.py`)
- [ ] Define canonical `BoardSpec v1` envelope (`topology`, `usage_intent[]`, `canvas`, `layers[]`, `zones[]`, `graph: {symmetric, nodes, edges}`, `validation`) with zero-breakage compatibility adapter for existing `hybrid_grid_fsm` dungeon specs.
- [ ] Implement `validate_board_spec(spec)` checking edge symmetry (`u ∈ adj[v] ⇔ v ∈ adj[u]`), orphan/disconnected nodes, invalid edge endpoints, portal alignment, and track continuity.
- [ ] Upgrade visual triage (`src/book_cursor.py`) to classify `map`/`board` into `topology` + `usage_intent[]` (and detect `card_sheet` blocks), with manual override selectors in Studio's Block Inspector.
- [ ] Allow standalone board/card image ingestion (`.png`/`.jpg`/`.webp` directly in Studio, not only multi-page PDFs) so physical board games (e.g., *Wizard's Quest*, *Monopoly*, *Clue*) can be digitized standalone.

### Phase 2 — Topology-Specific OpenCV + Ruled-VLM Extractors (`src/board_extractors/`)
- [x] **`square_grid` (dungeon floor/wall baseline):** `src/map_grid_extractor.py` (1D autocorrelation grid pitch + lossless `floor_rects` + coordinate-ruled overlay + BFS corridor distances).
- [ ] **`square_grid` (multi-terrain extension):** Add multi-class terrain RLE (land/water/city/forest/mountain) for strategy grids (*Strategic Conquest*, *Scrabble*, *Chess*).
- [ ] **`polygon_regions`:** OpenCV edge/watershed segmentation + Douglas-Peucker polygon simplification + **automatic shared-border symmetric adjacency derivation** + centroid-numbered overlay for VLM territory names, region groups, castles/strongholds, water obstacles, and bridge/tunnel crossings (*Wizard's Quest*, *Risk*, *Diplomacy*).
- [ ] **`track`:** OpenCV perimeter-band / concentric-ring / serpentine-grid / radial-spoke detector extracting ordered `spaces[]`, color groups, corners, and explicit jump edges (`go_to_jail`, `chute`, `ladder`, `shortcut`) (*Monopoly*, *Game of Life*, *Chutes & Ladders*, *Trivial Pursuit*, *Duck-Duck-Goose*).
- [ ] **`hex_grid`:** OpenCV 60° 2D-FFT / Hough lattice detector + axial `(q, r)` sparse hexes + optional vertex & edge placement graphs (*AD&D Wilderness*, *Catan*, *BattleTech*).
- [ ] **`point_to_point`:** OpenCV node-marker + route-curve extractor + typed/weighted multi-graph labeling (*Ticket to Ride*, *Pandemic*, *Scotland Yard*, *Nine Men's Morris*).
- [ ] **`hybrid_composite`:** Multi-layer composer linking e.g. `square_grid` hallways + `polygon_regions` rooms + doorway `portals` + diagonal secret passages (*Clue*) or `track` perimeter + center card `zones` (*Monopoly*).

### Phase 3 — Universal Pure-Spec `Test Redraw` SVG & Interactive Studio Board Editor
- [ ] Generalize `render_map_spec_svg()` → `render_board_spec_svg(spec)` supporting all 6 topologies + `usage_intent`-aware overlays (BFS distances for `tactical_combat`, territory colors & symmetric adjacency web for `area_control`, directional step/jump arrows for `track_progression`, vertex/edge sites for `placement_tiling`).
- [ ] Add interactive editing inside Studio's **Test Redraw** modal: drag polygon vertices/room anchors, click two nodes to toggle adjacency edges or special crossings (`bridge`, `tunnel`, `secret_door`, `chute`), edit `usage_intent` tags, and view live symmetry/orphan validation badges.

### Phase 4 — `CardDeckSpec v1` Sheet Slicer & Deck Studio
- [ ] OpenCV card-grid / contour slicer splitting scanned card sheets into per-card crops + structured OCR for `standard_playing`, `event_petition` (*Wizard's Quest* Petition, *Monopoly* Chance), `property_deed_clue` (linked directly to `BoardSpec` node IDs), `entity_stat_card` (CCG/RPG spells & monsters), `tarot_oracle`, and `modular_tile_token` (`N/E/S/W` edge sockets for *Carcassonne*).
- [ ] Wire every card's art box directly into our **Diffusion Spec + Approved Alternate Images (`asset_variants`)** pipeline for drop-in custom art decks.

### Phase 5 — Zero-DOM Game Engine & VTT Exporters
- [ ] Export any validated `BoardSpec v1` + `CardDeckSpec v1` to:
  - Canonical `board_spec.json` & `deck_spec.json`
  - Pure zero-DOM ES Module (`board-data.js` / `deck-data.js` — matching the decoupled engine pattern used by standalone browser games like *Wizard's Quest* & *Strategic Conquest*)
  - Universal VTT (`.dd2vtt`) for tactical grids & print-ready SVG sheets.

---

## 8. Stage 3 Specification: Pageless Manual Compositor, Map-Reduce Pyramid & Library Packaging

Stage 3 packages ingested pages (Stage 1) and leaf semantic graphs (Stage 2) into a **human-readable web manual**, a **multi-tier Map-Reduce knowledge pyramid**, and a **cross-book AI DM metadata library** (all stored locally under gitignored BYOB `workspace/` / `packages/` directories).

```mermaid
flowchart TD
    S1["Stage 1 Pages<br/>decoded_p-*.json + book_map.json + assets/"] --> COMP["A. Pageless Manual Compositor<br/>Deterministic Cut-and-Paste + Cross-Page Stitching + Link Resolver"]
    S2["Stage 2 Leaf Index<br/>Level 0 Chunks + 768-d Vectors + Graph"] --> MR["B. Book-Role Map-Reduce Summarizer<br/>Level 1 Section -> Level 2 Chapter -> Level 3 Book Brief"]
    COMP --> PKG["C. Packaged Book Bundle (packages/book_id/)<br/>manifest.json + citation_registry.json + manual/ + summaries/ + data/"]
    MR --> DB["Upsert Level 1-3 Vectors + SUMMARIZES Edges<br/>knowledge/dnd_rules.db"]
    MR --> LIB["D. AI DM Bookshelf Catalog<br/>knowledge/library_catalog.json"]
    DB --> UI["E. Studio Alternate Views<br/>Pageless Reader + 2D/3D Graph Explorer"]
```

### 8.1 Pageless Web-Ready Manual Compositor (`src/book_compositor.py`)
* **Primary Output (Multi-File Web/Obsidian Ready) + Optional Single-File Export:**
  * `manual/README.md` (cover art, book metadata, clickable master TOC, verification status)
  * `manual/chapters/01-<slug>.md ... NN-<slug>.md` (reorganized along `book_map.json` chapters or running-header/section boundaries)
  * `manual/tables.md` (master rollable & lookup table compendium deep-linked back to chapters)
  * `manual/glossary.md` (alphabetical definitions & abbreviations, target for `q.v.` links)
  * `manual/maps.md` (pure-JSON SVG redraws + WebP originals + linked room keys)
  * `manual/assets/` (copied `.webp` artwork honoring user's `active_asset_id` approved variant or original scan)
  * Optional `--single-file` export emitting compiled `manual/book_pageless.md`.
* **Deterministic Stitching & Link Resolution (Zero LLM Prose Rewriting):**
  * **Prose & Hyphenation:** Seamlessly stitches split sentences/words across columns and page boundaries (including pages with `polished_markdown`).
  * **Continued Tables:** Detects split multi-page tables sharing column counts/headers (or `(Continued)` titles) and merges rows into one intact Markdown & structured JSON table while preserving multi-page provenance (`pages: [34, 35]`).
  * **Pageless Provenance:** Removes repeated print running headers from flowing prose and inserts lightweight inline page anchors (`<a id="p33"></a>` + unobtrusive `[DMG p. 33]` citation badges).
  * **Clickable Cross-References:** Assigns stable `#slug` anchors to every heading, table, map, and glossary entry, rewriting `See <SECTION>`, `(q.v.)`, `p. N`, and cross-book refs (`PHB p. 102`, `MM`) into navigable links.
* **Canonical Citation & Media Push Registry (`citation_registry.json`):**
  * Maps every canonical URI (`gygaix://<book_id>/<chapter_slug>/<item_slug>`) bidirectionally to:
    * Human/player pageless Markdown path + `#anchor`
    * Original print citation (`DMG p. 33`, `pdf_page: 34`)
    * `semantic_index.db` node ID (`Level 0` / `Level 1` / `Level 2`)
    * Executable table key (`data/tables_executable.json`) or `BoardSpec` map JSON
    * Pushable player media payload (`asset_path`, `caption`, `narrative_snippet`) for sending art/handouts to player mobile/tablet/web clients.
  * *(Deferred Enhancement: optional `audience` field reserved for future section-level `player_safe` vs. `dm_only` handout filtering.)*

### 8.2 Book-Role-Aware Map-Reduce Summarizer & AI DM Library (`src/book_summarizer.py`)
* **Book Archetype Profiles (`book_role`):**
  * `core_rules` (`DMG`, `PHB`): extracts mechanics, exceptions/edge-cases, rollable tables, cross-book rules references, and glossary terms.
  * `adventure_module` (`B4`, `S1`, `S3`, `X1`, `KotB`): extracts campaign premise & hooks, dungeon/region levels, factions & NPC motivations, key monsters/treasures, traps/secrets, linked `BoardSpec` maps, and player-facing media/read-aloud scenes.
  * `bestiary` (`MM`, `FF`): extracts creature directory, ecology/habitat, special attacks/defenses, treasure types, and HD/XP tiers.
  * `setting_supplement` (`DDG`, Gazettes) & `board_card_game`: tailored lore/pantheon or rules/setup/turn-sequence schemas.
* **Three-Tier Incremental Pyramid (Chapter SHA-256 Hash Cached):**
  * **Level 1 (`section_summary` — MAP):** 1 `gemma4:latest` (`think=False`, JSON mode) pass per subsection/area (~2–10 pages) outputting `tldr`, role-tailored structured fields, `tables_used[]`, `media_assets[]`, and `drill_down_ids[]`.
  * **Level 2 (`chapter_summary` — REDUCE):** Synthesizes Level 1 cards into a Chapter or Dungeon-Level Dossier (`when_to_consult`, `subsystems_or_factions[]`, `key_tables[]`, `section_ids[]`).
  * **Level 3 (`book_summary` — ROOT):** Synthesizes Level 2 dossiers into a compact ~1,500-token **Book Brain Card** (`summaries/book_brief.json/.md`) injectable directly into an AI DM's system prompt.
  * **Level 4 (`knowledge/library_catalog.json` — LIBRARY):** Aggregates all Level 3 Book Briefs across the workspace so the AI DM sees its entire bookshelf (roles, editions, verification coverage, top tables/maps, and entry URIs).
* **Dual-Speed Query API (`src/semantic_index.py`):**
  * `search_rules(query, mode="fast")` — default ~60 ms Level 0 RRF + FTS5 + metanym + 1-hop graph expansion.
  * `search_rules(query, mode="drill_down")` — queries embedded Level 2/1 summary vectors first to build complete conceptual context, returning ranked `drill_down_ids[]` and optional hydrated verbatim Level 0 chunks.
  * `get_book_brief(book_id)` / `get_library_catalog()` / `resolve_ref(uri)` — zero-latency structural orientation and deep-link resolution.
* **Incremental & Partial-Book Support:** Works cleanly on partially decoded books (marking undecoded spans as `[Pending Ingestion: pp. X–Y]` and tagging draft vs. verified chapters in `manifest.json`), recomputing only chapters whose input page/asset hashes changed.

---

## 9. Interactive 2D/3D Semantic Graph & World Explorer (Studio Alternate Views)

To let humans, DMs, and builders visually explore the semantic universe of concepts, categories, gameplay themes, metanyms, Map-Reduce hierarchies, and cross-book links, Ingestion Studio provides alternate top-level views alongside the page editor:

* **Studio Navigation Modes:** `Ingest Studio` | `Manual Reader` | `2D Graph` | `3D Graph`
* **Graph API (`GET /api/graph/subgraph`):**
  * Queries `semantic_index.db` + NetworkX to return filtered `{nodes, links}` subgraphs scoped by `books[]`, `node_types[]` (`book_summary`, `chapter_summary`, `section_summary`, `rule`, `table`, `map`, `category`, `theme`, `glossary_term`), `edge_types[]` (`SUMMARIZES`, `IN_CATEGORY`, `HAS_THEME`, `REFERENCES`, `HAS_TABLE`, `CROSS_BOOK_REF`), or an ego-network (`center_id`, `depth=1..3`) around a semantic search hit — keeping client renders smooth (50–1,500 nodes at 60 FPS).
* **2D Graph Explorer (`tools/graph_2d.html`):**
  * **Toggleable Layout Physics:**
    * **Force-Directed ("Tension") Model:** Spring-attraction + charge-repulsion layout revealing organic concept clusters, cross-book bridges, and theme hubs.
    * **Straight / Hierarchical DAG & Radial Tree:** Deterministic layered top-down / radial layout ideal for browsing `Library -> Book -> Chapter -> Section -> Rule/Table/Map`.
  * Interactive filter chips, search-and-focus highlight, neighbor dimming on hover, and a slide-out **Node Inspector Drawer** displaying verbatim Markdown, artwork/SVG preview, rollable table data, and 1-click **"Open in Manual"** / **"Open Page in Studio"** jumps.
* **3D Graph Explorer (`tools/graph_3d.html`):**
  * WebGL 3D navigable space (3D force-directed tension model + optional **3D 768-d Semantic Cloud** mode projecting real 768-d embeddings via PCA/UMAP into `(x, y, z)` coordinates overlaid with graph edges).
  * Smooth camera fly-to on search/click, color-coding by Book / Category / Hierarchy Tier, and the same shared Node Inspector Drawer.

### Stage 3 Implementation Checklist (DONE)
- [x] **Phase 1 — Deterministic Pageless Manual Compositor (`src/book_compositor.py`):** Multi-file chapter Markdown (`manual/chapters/*.md`, `README.md`, `tables.md`, `glossary.md`, `maps.md`) + optional single-file `book_pageless.md`, cross-page prose/table stitching, active-asset bundling, `#slug` & cross-reference linker, and `citation_registry.json`.
- [x] **Phase 2 — Book-Role-Aware Map-Reduce Summarizer & Library Catalog (`src/book_summarizer.py`):** `core_rules` / `adventure_module` / `bestiary` / `setting_supplement` / `board_card_game` profiles, SHA-256 hash-cached Level 1→2→3 summarization, and unified `knowledge/library_catalog.json`.
- [x] **Phase 3 — Dual-Speed Retrieval & Graph Subgraph API (`src/semantic_index.py`, `server.py`):** Embed Level 1–3 summaries + `SUMMARIZES` edges, add `mode="fast" | "drill_down"`, `get_book_brief()`, `resolve_ref(uri)`, and `GET /api/graph/subgraph`.
- [x] **Phase 4 — Studio Manual Reader & 2D/3D Graph Explorers (`tools/studio.html`, `tools/reader.html`, `tools/graph_2d.html`, `tools/graph_3d.html`):** Publish/Package controls, Pageless Reader tab, and 2D (Straight/DAG + Force-Tension + Radial) & 3D (WebGL/Canvas Force-Tension + 768-d Semantic Cloud + 3D Hierarchy Planes) visual concept browsers.
