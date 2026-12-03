# gygAIx — Unified Operator, Player, DM & External AGI Manual

**Covers:**
- **Part I (Live Today):** Engine 1 Ingestion Studio (`/`), Canonical Page MD, Pageless Reader (`/reader`), 2D/3D Semantic Graph Explorers (`/graph`, `/graph3d`), and `/chat` 10-Page Multi-Shot Rules Workbench.
- **Part II (Engine 2 Playable AI DM + UX Mocks):** Multi-Channel Virtual Table (`/table`), Virtual Character Sheets & Cross-Campaign Hero History, Player Helper Agent, Spoiler-Safe Cited Page Viewer, Fog-of-War Explorable Maps, DM Co-Pilot / 5W+H Sifter & NPC Dossier Console, and External AGI / MCP Skill Integration.

*(For architecture, schemas, ADRs 001–010, and the phased roadmap, see [`docs/MASTER_SPEC.md`](MASTER_SPEC.md).)*

---

# PART I — LIVE SYSTEM OPERATOR MANUAL (BUILT & RUNNABLE TODAY)

## 1. Prerequisites, Split-Host Topology & Quick Start

### 1.1. Hardware & Split-Host Services
gygAIx strictly separates heavy vision/language models from fast 768-d embeddings so VRAM never thrashes:

| Service | Host & Port | Models | Purpose |
| :--- | :--- | :--- | :--- |
| **LAN GPU Ollama** | `http://192.168.0.9:11434` | `richardyoung/olmocr2:7b-q8`, `gemma4:latest` (`think: false`) | High-accuracy OCR, table decoding, rationalizer QA, Map-Reduce summaries, `/chat` synthesis |
| **Localhost Ollama** | `http://127.0.0.1:11434` | `nomic-embed-text:latest` (768-d, ~260 MB) | Fast `<75ms` 768-d semantic search & tool indexing *(uses IPv4 `127.0.0.1` to skip Windows IPv6 delay)* |
| **Draw Things (Optional)** | `http://192.168.0.9:7860` | Flux / SDXL | Optional alternate artwork generation for book illustrations & scene pushes |

*(Override endpoints anytime via `OLLAMA_VLM_URL`, `OLLAMA_EMBED_URL`, and `DRAW_THINGS_URL` environment variables.)*

### 1.2. Setup & Launch (Windows / PowerShell)
```powershell
# 1. Install Python dependencies
py -m pip install -r requirements.txt

# 2. Place your legally owned PDF manuals in books/ (strictly gitignored BYOB)
#    e.g., books\dmg.pdf, books\ph.pdf, books\mm.pdf, books\b2.pdf

# 3. Launch the unified FastAPI web workbench
py server.py
# Open http://127.0.0.1:8765
```

### 1.3. Top-Level Web Navigation (5 Live Views)
| Route | View | What You Do Here |
| :--- | :--- | :--- |
| `/` | **Ingest Studio** | Slice PDF layouts, review/fix blocks, edit Canonical Page MD, run QA/Rationalizer, decode pages, rebuild 768-d graph & Stage 3 Manual |
| `/reader` | **Pageless Manual** | Read stitched chapter-based web manuals, rollable tables, glossary (`q.v.`), and pure-JSON SVG maps |
| `/graph` | **2D Semantic Graph** | Visually browse Books → Chapters → Sections → Rules/Tables/Themes in DAG, Radial, or Force-Tension layouts |
| `/graph3d` | **3D Graph Explorer** | Fly through WebGL 3D concept clusters & 768-d PCA Semantic Clouds |
| `/chat` | **Rules & DM Chat** | Multi-shot 10-page `gemma4` Q&A workbench with Auto Direct/Map-Reduce, Campaign Context slots, and clickable `[BOOK p. N]` page previews |

---

## 2. Engine 1 Ingestion Studio Workflow (`/`)

1. **Select Book & Reference Corpus:** Choose a PDF from the top book dropdown. On first open, pick any already-ingested same-edition books in the **Reference Corpus** modal so verified glossary & index metanyms assist OCR from page 1.
2. **Pre-Read (`Pre-Read Book`):** Scans TOC, Index, and Glossary to generate `book_map.json` (piecewise printed-page anchors + per-page topic hints).
3. **Layout Sweep & Interactive Canvas Editing:**
   - Run **Layout Sweep** (or let the ambient background worker slice pages automatically).
   - Inspect bounding boxes on the center canvas: `+ New Box`, `Multi-Select`, `Merge`, `Delete`, drag-to-move, 8 resize handles, and edit `role` (`paragraph`, `table`, `illustration`, `map`, `header`, `running_header`) and `reading_order`.
   - Click **`Save Layout`** — manual `reading_order` and layout edits are permanently protected (`human_edited_layout=True`) even on future full decodes.
4. **Canonical Page MD (One-Way Pipe) & `Merge Tables`:**
   - **Data Flow:** `Layout Blocks → Canonical Page MD → 768-d Vector DB / tables.json / Stage 3 Manual`.
   - You can freely edit the **Full Page Markdown** directly (e.g., fixing complex cross-column tables) and click **`Save Raw MD`**; downstream indexing, `tables.json`, `/reader`, and `/chat` all consume your canonical Markdown automatically.
   - Click **`Merge Tables`** to automatically collapse adjacent split-table segments and deduplicate repeated headers in one click.
   - If you later edit or re-OCR an individual block on a page with manual raw edits, Studio opens a **3-choice Protection Modal**:
     - **`Patch into Canonical MD`** (updates only that block's slice if cleanly anchored),
     - **`Keep My Canonical MD`** (updates block record only, leaves your manual raw MD untouched), or
     - **`Reset from All Blocks`** (rebuilds canonical MD fresh from all blocks).
5. **QA Rationalizer & Verify:**
   - Click **`Rationalize Page`** for `gemma4` semantic QA + OpenCV pixel-exact patch proposals; check desired fixes and click **`Apply Selected & Decode Changed`**.
   - Click **`✓ Verify`** once a page looks clean (locks the page against batch overwrites).
   - Use the sidebar **`Flagged`** filter to jump straight through any queued visual/OCR glitches.
6. **Publish to Rules Brain & Stage 3 Manual:**
   - Click **`Rebuild 768-d Index`** to update `knowledge/dnd_rules.db`.
   - Click **`Compose & Summarize`** to generate the Pageless Manual (`/reader`), `tables_executable.json`, `citation_registry.json`, and Level 1–3 Map-Reduce Pyramid.

---

## 3. Using `/chat` — 10-Page Multi-Shot Rules Workbench (Live Today)

Open `http://127.0.0.1:8765/chat`:

1. **Scope Your Books:** Toggle which ingested books (e.g., `DMG`, `PHB`) are active in the left drawer.
2. **Optional 1-Page Campaign Context Slots:** Expand and edit **Session / DM Plan**, **Journey Narrative**, and **Character / Party Profile** (each capped at 1 page = `3,800 chars`), plus automatic **Immediate History** compaction (1 page).
3. **Ask Multi-Shot Questions:**
   - *Turn 1 (Broad list across >5 pages):* `"What are my level 4 cleric spells?"` → Automatically enters **`map_reduce`** mode (3-page batches → unified list) when relevant rules span >5 pages.
   - *Turn 2 (Focused drill-down):* `"Tell me more about Cure Serious Wounds"` → Follow-up query rewriter resolves the pronoun/topic and switches to **`direct_pages`** (5 full canonical pages) for exact verbatim stats!
4. **Inspect Grounded Provenance:** Watch the **10-Page Budget Meter** in the header (`5p Rules + 1p Plan + 1p Narrative + 1p Character + 1p History + 1p Sys/Out`), and click any **`[BOOK p. N]`** badge to slide open the canonical page preview right inside `/chat`.

---

## 4. CLI Quick Reference & Automated Verification

```powershell
# Book Pre-Read & CLI Ingestion
py -m src.prereader books\dmg.pdf
py -m src.ingest books\dmg.pdf --pages 34-37
py -m src.ingest --query "how much does a sage cost per day"

# Stage 3 Manual Composition & Map-Reduce Summary Pyramid
py -m src.book_compositor dmg
py -m src.book_summarizer dmg

# Run Full Automated Regression Suite (67 unit/API tests, 100% copyright-free)
py -m unittest discover -s tests -q

# Run 5-View Headless Playwright UI Smoke Test (requires server.py running on :8765)
py tests\test_headless_ui_smoke.py
```

---

# PART II — ENGINE 2 PLAYABLE AI DM MANUAL & UX WIREFRAME MOCKS

*(Design & operator manual for the Engine 2 Playable Table `/table`, Player Helper, Virtual Sheets, Fog-of-War Maps, DM Co-Pilot Console, and Open AGI Ecosystem specified in [`docs/MASTER_SPEC.md`](MASTER_SPEC.md).)*

---

## 5. UX Mock 1 — Main Multi-Channel Virtual Table (`/table`)

Every human player opens `/table?campaign=hommlet_01`. Notice how **Public Chat**, **Private DM Whispers**, **Player Helper**, **System-Updated Virtual Character Sheet**, **Explorable Fog-of-War Map**, and **Clickable Rule Citations** live together without clutter:

```text
+==================================================================================================================+
| gygAIx TABLE   [Campaign: Village of Hommlet (AD&D 1e · Streamlined)]   Day 2 · 21:15   [Sheet] [Map] [Books]    |
+========================+=========================================================+===============================+
| CHANNELS               |  # PARTY + DM  (Public Table)             [Mode: Play]  | RIGHT DRAWER:                 |
| > # Party + DM     (2) |---------------------------------------------------------| [Sheet] [Map] [Citation]      |
|   @ Whisper DM     (1) |  [DM · Scene Director]                          21:14   |-------------------------------|
|   ? Player Helper      |  Torchlight flickers off the damp flagstone of the      | VIRTUAL CHARACTER SHEET       |
|   * DM Backstage*      |  Moathouse Guardroom (Room 2). Two scarred orcs spin    | (System-Updated · Read-Only)  |
|   (*DM Co-Pilot only*) |  around from a dice table, grabbing notched falchions!  |                               |
|                        |  Cited: [T1 p. 11 (Safe)] [MM p. 76]                    | ALDRIC OF VELUNA              |
|------------------------|                                                         | Lv 3 Magic-User · Neutral Good|
| PARTY ROSTER           |  [Aldric (Human)]                               21:15   | HP: [#######---] 9 / 12       |
| * Aldric   Lv3 M-U     |  "I cast Magic Missile at the left orc!"                | AC: 8 (Asc 12)   THAC0: 20    |
|   HP 9/12  AC 8        |                                                         | XP: 6,420 / 10,000  (64%)     |
| * Sera     Lv3 Cleric  |  [DM · Magic Agent · Mechanics Resolved]        21:15   | Enc: 6 / 10 STR slots         |
|   HP 18/18 AC 3        |  Two violet bolts streak unerringly across the room     |                               |
| * Vex [AGI] Lv3 Thief  |  and slam into Orc #1's chest, dropping him cold!       | MEMORIZED SPELLS (Lv 1 / Lv 2)|
|   HP 11/14 AC 5        |  Orc #2 snarls and checks his nerve...                  |  Lv1: [x] Magic Missile (1/2) |
|   (API Connected)      |                                                         |       [ ] Sleep         (1/1) |
|                        |  +---------------------------------------------------+  |  Lv2: [ ] Web           (1/1) |
|------------------------|  | v MECHANICS & DICE DRAWER  (0 LLM Math · Verified)|  |                               |
| ACTIVE SCENE           |  |  • Check: Aldric Magic Missile slot (2 -> 1)  OK  |  | CONDITIONS                    |
| Moathouse — Level 1    |  |  • Rule : Lv3 = 2 missiles @ 1d4+1 auto-hit       |  |  • Torch Carrier (40m left)   |
| Light: Torch (30 ft)   |  |  • Roll : 2d4+2 => [3, 4] + 2 = 9 dmg             |  |                               |
| Combat: Round 1        |  |  • State: eph_orc_01 HP 6 -> -3 (DEAD)            |  | QUICK LINKS                   |
|  1. Party (d6: 5)  <-- |  |  • Morale: eph_orc_02 2d6 => 9 (Fails! Retreats)  |  | [View Full Sheet & History]   |
|  2. Orcs  (d6: 2)      |  |  • Cite : [PH p. 67] [DMG p. 67] (Click to view)  |  | [Pull Up Explorable Map]      |
|                        |  +---------------------------------------------------+  |                               |
|                        |                                                         |-------------------------------|
|                        |  +---------------------------------------------------+  | QUICK ACTION BAR              |
|                        |  | PENDING ROLL (Sera): Roll 1d20 to hit Orc #2      |  | [Roll d20] [Roll d6] [Rest]   |
|                        |  |   [ Roll 1d20 ]   or enter tabletop roll: [ __ ]  |  |                               |
|                        |  +---------------------------------------------------+  |                               |
|                        |---------------------------------------------------------|                               |
|                        | [Public v] Message / Action...              [Send ->]   |                               |
+========================+=========================================================+===============================+
```

### Key UX Behaviors in `/table`
- **Switching to `@ Whisper DM`:** Opens a private 1:1 thread between the player and the AI DM (e.g., *Vex the Thief whispers: "While they fight, I slip into the dark alcove to check the chest for poison needles"*). Other players and external AGIs see **nothing** unless Vex triggers a loud observable event!
- **Switching to `? Player Helper`:** Opens your personal spoiler-free rules & sheet assistant (e.g., *"Can my Magic Missile hit an enemy behind partial cover?"* or *"How much XP do I need for Level 4?"*). Never mutates game state and can never leak DM secrets.
- **Clicking `[PH p. 67]` or `[T1 p. 11 (Safe)]`:** Automatically switches the Right Drawer to the **`[Citation]`** tab (see Mock 1C below).

---

## 6. UX Mock 1B & 1C — Explorable Fog-of-War Map Drawer & Spoiler-Safe Citation Viewer

### Mock 1B — Right Drawer: `[Map]` Tab (Fog-of-War over Engine 1 `BoardSpec` SVG)
```text
+---------------------------------------------------+
| [Sheet]  [*Map*]  [Citation]      [Expand Full ->]|
|---------------------------------------------------|
| MOATHOUSE — LEVEL 1     Scale: 1 sq = 10 ft       |
| View: [Party Shared v]   (Vex has +2 scouted rms) |
|                                                   |
|   ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░   |
|   ░░░░░░░░░░░+========+░░░░░░░░░░░░░░░░░░░░░░░░   |
|   ░░░░░░░░░░░|  [3]   |░░░░░░░░░░░░░░░░░░░░░░░░   |
|   ░░░░░░░░░░░| Dimmed |░░░░░░░░░░░░░░░░░░░░░░░░   |
|   ░░+--------+===[D]==+--------+░░░░░░░░░░░░░░░   |
|   ░░| [1] Entry  |  [2] Guard  |░░░░░░░░░░░░░░░   |
|   ░░|  (Memory)  |  @A @S  xO1 |░░ UNEXPLORED ░   |
|   ░░|            D    @V   O2! |░░  (Stripped ░   |
|   ░░+------------+-------------+░░  by Server)░   |
|   ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░   |
|                                                   |
| Legend:                                           |
|  White = Currently Visible (Torch 30ft)           |
|  Dim   = Explored Memory (Static walls, no foes)  |
|  ░     = Unexplored Fog (Zero server data sent)   |
|  @A/@S/@V = PCs   xO1 = Dead   O2! = Visible Foe  |
|                                                   |
| [+ Add Pin]  [Measure BFS]  [Share Scouted Map]   |
+---------------------------------------------------+
```

### Mock 1C — Right Drawer: `[Citation]` Tab (Rulebook vs. Spoiler-Safe Module Page)
```text
+---------------------------------------------------+
| [Sheet]  [Map]  [*Citation*]                      |
|---------------------------------------------------|
| Case 1: Core Rulebook Citation — [PH p. 67]       |
|  Badge: [CORE RULES · FULL CANONICAL PAGE]        |
|  ### Magic Missile (Evocation)                    |
|  Level: 1  | Range: 6" + 1"/level | Casting: 1 sg |
|  "Use of the magic missile spell creates one or   |
|   more missiles of magical energy... each does    |
|   2-5 hit points of damage (d4+1)..."             |
|  [Open Full Section in /reader]                   |
|---------------------------------------------------|
| Case 2: Adventure Module Citation — [T1 p. 11]    |
|  Badge: [ADVENTURE MODULE · SPOILER-SAFE SLICE]   |
|  ### Area 2 — Guardroom (Revealed Text Only)      |
|  > "Rough wooden stools surround a scarred table  |
|  >  littered with bone dice and greasy trenchers."|
|  [!] DM Notes, Hidden Traps & Unvisited Rooms     |
|      Redacted Automatically by Visibility Guard   |
+---------------------------------------------------+
```

---

## 7. UX Mock 2 — Hero Profile Modal (Virtual Sheet, Current Progression & Cross-Campaign History)

Clicking **`[View Full Sheet & History]`** opens the player's persistent **Hero Vault** modal (`heroes.db` + `world_state.db`):

```text
+=======================================================================================================+
| HERO VAULT: ALDRIC OF VELUNA (Human · Lv 3 Magic-User · Neutral Good)                        [ Close ]|
| Tabs:  [ Virtual Sheet ]   [ *Current Progression* ]   [ Cross-Campaign History ]   [ Spellbook ]     |
+=======================================================================================================+
| CURRENT CAMPAIGN: The Village of Hommlet (Active · Session 4 · Started Nov 2026)                      |
|                                                                                                       |
| LEVEL PROGRESSION                                                                                     |
|  Level 3 -> Level 4:  [################--------]  6,420 / 10,000 XP  (3,580 XP to Lv 4)               |
|  XP Rule: 1 GP = 1 XP (awarded on safe return to Hommlet) + Defeated Foes                             |
|                                                                                                       |
| RECENT PROGRESSION LOG (Auto-Recorded by Orchestrator)                                                |
|  • Session 4 (Day 2): Defeated Moathouse Guardroom Orcs (+180 XP share)                               |
|  • Session 3 (Day 1): Hauled 940 gp loot back to Welcome Wench (+940 XP, +313 gp)                     |
|  • Session 2 (Day 1): Earned Trust +2 with Ostler Gundigoot (Unlocked Hommlet Rumors)                 |
|  • Session 1 (Day 1): Arrived in Hommlet; copied *Web* into traveling spellbook (-200 gp)             |
|                                                                                                       |
| ACTIVE QUESTS & FACTION STANDING                                                                      |
|  • [Active] Investigate bandits operating out of the ruined Moathouse                                 |
|  • [Active] Uncover who in Hommlet is tipping off raiders on the East Road                            |
|  • Hommlet Militia (Burne & Rufus): Friendly (+1)  |  Welcome Wench: Warm (+2)                        |
+-------------------------------------------------------------------------------------------------------+
| PREVIEW OF [ Cross-Campaign History ] TAB (Portable Hero Identity across Campaigns!)                  |
|                                                                                                       |
| CAREER SUMMARY (Auto-Compacted · Portable to Any New Campaign):                                       |
|  "Aldric survived the Caves of Chaos as an apprentice wizard, recovering the Silver Signet of the     |
|   Keep before traveling west to Hommlet in search of lost magical treatises."                         |
|                                                                                                       |
| CAMPAIGN ARCHIVE:                                                                                     |
|  1. [COMPLETED] B2 — The Keep on the Borderlands (Lv 1 -> Lv 3 · 6 Sessions)                          |
|     • Notable Deeds: Sealed the Shrine of Evil Chaos; brokered truce with Kobold clan                 |
|     • Relics Carried Forward: Silver Signet (+1 reaction w/ lawful garrisons), Wand of Magic Det (4c) |
|     • Scars & Titles: "Bane of the Kobold Caves"                                                      |
|  2. [ACTIVE]    T1 — The Village of Hommlet (Lv 3 -> Current · 4 Sessions)                            |
+=======================================================================================================+
```

---

## 8. UX Mock 3 — DM Co-Pilot & Orchestrator Inspector (`* DM Backstage`)

Optional backstage view for a human DM Co-Pilot (or developer auditing how wisely LLM calls are being spent):

```text
+=======================================================================================================+
| DM BACKSTAGE & ORCHESTRATOR INSPECTOR     [House Rules: Streamlined 1e]     [Undo Last Turn (Seq 84)] |
+==================================================+====================================================+
| 5W+H INTENT & GRAPH SIFTER AUDIT (Last Msg #84)  | LIVING NPC & EPHEMERAL SHEET CONSOLE               |
|--------------------------------------------------|----------------------------------------------------|
| Input  : "I cast Magic Missile at the left orc!" | [Active Ephemeral Sheets (Scene: Guardroom)]       |
| Channel: party_all (Sender: pc_aldric)           |  • eph_orc_01  HP -3/6  AC 6  [DEAD]  [Promote]    |
| Parser : Tier-1 DETERMINISTIC (0 LLM calls, 3ms) |  • eph_orc_02  HP  5/5  AC 6  [FLEEING] [Promote*] |
|                                                  |    (*Click Promote -> generates persistent Dossier)|
| 5W+H EXTRACTED:                                  |                                                    |
|  Who : actor=pc_aldric, target=eph_orc_01        | [Persistent NPC Dossiers (Scene / Region)]         |
|  What: CAST_SPELL (Magic Missile)                |  v Ostler Gundigoot (Welcome Wench)  Trust: +2     |
|  Where: moathouse:room_2   When: combat_round_1  |    Goals   : Keep inn safe & profitable            |
|  Why : neutralize_enemy    How : arcane_spell    |    Agenda  : Reports suspicious folk to Burne      |
|  Themes  : [combat, arcane_magic]                |    Secrets : [LOCKED (Need Trust>=3)] Rannos Davl  |
|  Metanyms: [magic missile, d4+1, auto-hit, M-U]  |              receives late-night east road visitors|
|                                                  |    Progress Notes:                                 |
| SIFTED GRAPH CLUSTERS (0 LLM calls, 42ms):       |     • Turn 12: Gave party Moathouse road rumors    |
|  [Cluster 1 · Kept] PH p.67 Magic Missile (0.94) |     • Turn 41: Impressed by Aldric's Keep signet   |
|  [Cluster 2 · Kept] DMG p.67 Morale Check (0.81) |     • Turn 58: Privately warned Burne of strangers |
|  [Pruned] 14 off-theme nodes dropped (-82% tok)  |                                                    |
|                                                  | [+ Add Progress Note] [Reveal Secret to Player...] |
| LLM COST THIS TURN:                              |----------------------------------------------------|
|  Parse: 0 | Math: 0 | Narrate: 1 (2.4k / 10p)    | [Push Safe Handout to Party] [Override State...]   |
+==================================================+====================================================+
```

### Mock 3B — World Settings & House Rules Tool-Gating Panel
House rules are configured once at the **`World`** level (inherited by every campaign inside that World) and **live-filter the Dynamic Tool Registry** so disabled mechanics never waste LLM tool tokens or clutter virtual character sheets:

```text
+=======================================================================================================+
| WORLD SETTINGS: OERTH / GREYHAWK (AD&D 1e)          Campaigns in World: [B2 Keep] [T1 Hommlet] [+New] |
| Preset: [ RAW 1e ]  [ *Streamlined 1e* ]  [ Heroic Modern ]  [ Custom ]             [ Save & Apply ]  |
+===================================================+===================================================+
| HOUSE RULES (Applied to All Campaigns in World)   | LIVE TOOL REGISTRY IMPACT (Deterministic Filter)  |
|---------------------------------------------------|---------------------------------------------------|
| BOOKKEEPING                                       | ACTIVE TOOLS FOR THIS WORLD (19 loaded, <3ms):    |
|  Encumbrance   : [ Ignore Trivial           v ]   |  + roll_hazard_die         (from Abstract Hazard) |
|  Light & Turns : [x] Abstract Hazard Die (d6)     |  + check_costly_component  (from Costly Only)     |
|  Consumables   : [x] Ignore minor ammo & rations  |  + roll_side_initiative    (from Side d6 Init)    |
|  Components    : [x] Costly components only       |  + resolve_attack_ascending(from Ascending AC)    |
|  XP Tracking   : [ GP on Town Return        v ]   |  + tick_deaths_door_bleed  (from -10 HP Rule)     |
|                                                   |  + invoke_i_know_a_guy     (1/arc player token)   |
| COMBAT & SURVIVAL                                 |                                                   |
|  Initiative    : [ Side d6 (Drop Segments)  v ]   | PRUNED / DISABLED TOOLS (0 tokens sent to LLM!):  |
|  Armor Class   : [x] Ascending AC (Flipped THAC0) |  - calculate_gp_encumbrance   [DISABLED]          |
|  Death's Door  : [x] Survive to -10 HP (bleed)    |  - calculate_slot_encumbrance [DISABLED]          |
|  Death Saves   : [x] Hidden (DM Private Channel)  |  - track_10min_torch_turns    [DISABLED]          |
|  Quick Potions : [x] Drink while moving/attacking |  - deduct_standard_ammo       [DISABLED]          |
|  Morale/React  : [x] 2d6 Reaction & Morale Rolls  |  - check_minor_spell_comp     [DISABLED]          |
|                                                   |  - resolve_weapon_speed_seg   [DISABLED]          |
| HERO CREATION & ROLEPLAY                          |                                                   |
|  Stat Gen      : [ 4d6 Drop Lowest          v ]   | AUTO RAG OVERRIDE:                                |
|  Level 1 HP    : [x] Max Hit Die at Level 1       |  When DMG/PHB RAW pages conflict with an active   |
|  Story Token   : [x] "I Know a Guy" (1/arc)       |  rule above, IntentSifter injects a [WORLD HOUSE  |
|  Skill Checks  : [x] No Dogpiling + Skill Crits   |  RULE OVERRIDE] banner before calling any agent.  |
+===================================================+===================================================+
```

---

## 9. External AGI Ecosystem Quickstart (Mode A Player + Mode B MCP/Skill)

### 9.1. Mode A — Playing as an External AGI (`REST + SSE`)
Any external AGI receives a scoped campaign player token (`Authorization: Bearer gygaix_tok_hommlet_vex`) and plays alongside human players with identical rules and visibility guarantees:

```bash
# 1. Subscribe to live party + own private DM events (SSE)
curl -N -H "Authorization: Bearer $GYGAIX_TOKEN" \
  http://127.0.0.1:8765/api/v1/campaigns/hommlet_01/events

# 2. Read your system-updated Virtual Character Sheet & Progression
curl -H "Authorization: Bearer $GYGAIX_TOKEN" \
  http://127.0.0.1:8765/api/v1/campaigns/hommlet_01/sheet

# 3. Pull your Fog-of-War masked Map (unexplored cells stripped server-side)
curl -H "Authorization: Bearer $GYGAIX_TOKEN" \
  http://127.0.0.1:8765/api/v1/campaigns/hommlet_01/map

# 4. Send a Private Whisper to the DM (invisible to other players)
curl -X POST -H "Authorization: Bearer $GYGAIX_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"channel":"dm_private:pc_vex","text":"I silently check the northern archway for traps before stepping through."}' \
  http://127.0.0.1:8765/api/v1/campaigns/hommlet_01/messages

# 5. Ask the spoiler-free Player Helper a rules question (0 state mutation)
curl -X POST -H "Authorization: Bearer $GYGAIX_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question":"What is my level 3 thief percentage chance to find and remove traps?"}' \
  http://127.0.0.1:8765/api/v1/campaigns/hommlet_01/helper
```

### 9.2. Mode B — Mounting `gygAIx` as an AGI Skill / MCP Tool Server
External AGIs can also connect directly to Engine 1's knowledge base and Engine 2's play tools without opening a browser:

- **MCP Server Config (stdio or Streamable HTTP `/mcp`):**
  ```json
  {
    "mcpServers": {
      "gygaix": {
        "command": "py",
        "args": ["-m", "src.mcp_server", "--workspace", "D:\\D-and-D"]
      }
    }
  }
  ```
- **Portable Agent Skill (`skills/gygaix/SKILL.md`):** Documents all exposed tools (`gygaix_list_library`, `gygaix_search_rules`, `gygaix_read_page`, `gygaix_resolve_citation`, `gygaix_query_graph`, `gygaix_query_or_roll_table`, `gygaix_ask_rules_chat`, `gygaix_play_turn`) so any skill-aware AGI can read your books, traverse the 768-d rules graph, roll authentic tables, or join a live campaign out of the box.

---

## 10. Troubleshooting (Live Engine 1 & `/chat`)

- **`768-d search slow (~2s)`:** Ensure `OLLAMA_EMBED_URL` uses `http://127.0.0.1:11434` (not `localhost`, which triggers Windows IPv6 `::1` fallback timeout) and `nomic-embed-text:latest` is pulled locally.
- **VLM returns empty output / burns tokens:** Verify `think: false` is active on `gemma4:latest` calls on `192.168.0.9:11434` (handled automatically in `src/book_cursor.py` and `src/rules_chat.py`).
- **Port `8765` already in use:** Stop the existing `server.py` process before restarting, or run with `PORT=8766 py server.py`.
- **Canonical Page MD edits disappeared?** Never happens after the Canonical Page MD pipe upgrade: always choose **`Keep My Canonical MD`** or **`Patch into Canonical MD`** in the protection modal when tweaking individual blocks.
