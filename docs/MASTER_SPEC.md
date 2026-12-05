# gygAIx — Unified Master Architecture & Technical Specification

**Version:** 2.2 (Unified Engine 1 + Engine 2 + 5W+1H Factoid Graph & Heat-Based Multi-Query Architecture)  
**Status:** Authoritative Living Blueprint  
- **Engine 1 (Ingestion Studio, Content-Agnostic Block Normalizer, Canonical Page MD Pipe, Clean 768-d + 5W+1H Factoid Graph, Stage 3 Pageless Manual, 2D/3D Graph Explorers):** **BUILT & VERIFIED**  
- **Rules Chat Bridge (`/chat` 10-Page `gemma4` Budget + TOC/Index Corridor + Multi-Query Heat-Based Chunks):** **BUILT & VERIFIED**  
- **Engine 2 (Autonomous AI DM Runtime, Orchestrator, 5W+H Sifter, Virtual Sheets, Multi-Channel Play, Fog-of-War Maps, External AGI API & MCP/Skill Bridge):** **SPECIFIED & READY FOR PHASED BUILD**

*(Superseded v1 specs and early July 2026 design drafts are archived in [`turf/`](../turf/README.md).)*

---

## 1. Product Vision & Non-Negotiable Core Tenets

**gygAIx** is a local-first, deterministic-first **Autonomous AI Dungeon Master, DM Co-Pilot, and Tabletop Rules Knowledge Engine** that learns, indexes, and strictly enforces RPG rules directly from the user's legally owned published manuals and adventure modules — while staying completely open for **both humans and external AGIs** to play or call its tools.

### Core Tenets
1. **Automate Everything Possible Without an LLM Call (Deterministic-First):** LLMs are expensive, slow, and prone to arithmetic/state drift. Anything deterministic — dice rolling, attack matrices, saving throws, spell-slot/encumbrance math, virtual character sheet recomputation, visibility/channel ACLs, fog-of-war raycasting, table lookups, clock ticks, regex/entity 5W+H parsing, and graph sifting/clustering — MUST execute in pure Python with **0 LLM calls**. Reserve LLM tokens strictly for natural-language ambiguity, rules synthesis, NPC roleplay, and dramatic narration.
2. **The Rules Are in the Books (Grounded Provenance):** The AI never invents mechanics, spell effects, or table results. Every ruling cites verbatim extracted rules/tables (`[PH p. 67]`, `[DMG p. 33]`, `gygaix://...`), and players can click any citation to read the source rule or spoiler-safe module handout.
3. **No Blended Context & Explicit House Rules:** Strict system, edition, and campaign isolation. AD&D 1e sessions never bleed 5e rules; any deviations from RAW live in an explicit, toggleable **Campaign House Rules** layer enforced deterministically in Python.
4. **Strict Information & Visibility Isolation:** Public party chat, private 1:1 Player↔DM whispers, DM secrets, NPC hidden agendas, unrevealed module keys, and unexplored fog-of-war map regions are enforced deterministically in Python **before** any payload is sent to a UI client, external AGI, or LLM prompt.
5. **Living Worlds & Persistent Heroes:** Player Characters own system-updated virtual sheets, current campaign progression, and **portable Cross-Campaign History**; NPCs run on lightweight **Ephemeral Character Sheets** (promotable to persistent) paired with structured **Dossiers** and **Progress Notes**.
6. **Open-Door External AGI Interoperability:** Every player action, map view, sheet read, whisper, and citation is 100% API-driven so another AGI can play alongside humans — and Engine 1's books, 768-d graph, tables, and rules chat are exposed as a portable **Skill + MCP Server**.
7. **Local-First & Strict BYOB:** Runs 100% on user hardware (`127.0.0.1:11434` for 768-d embeddings; `192.168.0.9:11434` for local VLMs/LLMs with `think: false`; `192.168.0.9:7860` for optional Draw Things art). Zero copyrighted PDFs, decoded pages, or rule databases are ever committed to Git or used for model training.

---

## 2. Deterministic-First Boundary (Zero-LLM vs. LLM Task Matrix)

To spend local GPU/LLM cycles strictly where human-like judgment or prose is required, gygAIx enforces a hard architectural boundary:

| Subsystem / Task | Execution Tier | Calls LLM? | Concrete Mechanism |
| :--- | :--- | :---: | :--- |
| Dice rolling (`2d4+2`, `d%`, `4d6kh3`) & table rolls | Pure Python (`dm_tools.py`) | **NEVER (0)** | PRNG or paused Player-Roll prompt + `tables_executable.json` range match |
| Legality & precondition checks (spell memorized, ammo, alive, portal connected) | Pure Python (`dm_tools.py`) | **NEVER (0)** | Direct SQLite `world_state.db` + `BoardSpec` graph check |
| Combat math (Attack Matrix / THAC0 / Ascending AC, Saves, HP deltas, Death's Door, Encumbrance) | Pure Python (`rules_math.py`) | **NEVER (0)** | Exact table/formula lookup + house-rule config flags |
| Virtual Character Sheet updates & derived stats (PC & Ephemeral NPC) | Pure Python (`world_state.py`) | **NEVER (0)** | Atomic SQLite commit + deterministic stat recalculation + Event Ledger |
| Channel ACLs, DM secret redaction, Spoiler-Safe citation slicing | Pure Python (`visibility.py`) | **NEVER (0)** | Explicit `visibility_acl` filter applied pre-prompt & pre-API response |
| Fog-of-War computation (`unexplored` / `explored_memory` / `currently_visible`) | Pure Python (`fog_of_war.py`) | **NEVER (0)** | `BoardSpec` grid raycast + portal/door occlusion + light radius |
| Dungeon clock, torch/overload die, wandering monster intervals, spell expiry | Pure Python (`scene_clock.py`) | **NEVER (0)** | Deterministic turn/round counters & roll triggers |
| Structured commands, sheet/map queries, unambiguous actions (`"I attack Orc 1"`, `"show my spells"`) | Tier-1 `IntentSifter` | **NEVER (0)** | Regex + verb grammar + PC/NPC/spell/room entity linker + `metanyms.json` |
| Graph Sifting, Theme/Metanym expansion & Semantic Clustering | Pure Python + NumPy + NetworkX | **NEVER (0)** | 768-d cosine + FTS5 BM25 + 1–2 hop graph walk + cluster ranking (`<60ms`) |
| Ambiguous free-form natural-language 5W+H intent parsing | Tier-2 `IntentSifter` (Fallback) | **Micro-LLM (≤1.5k tok)** | `gemma4` `think=False`, `json_mode=True`, `temp=0.0` (only when Tier 1 < threshold) |
| Edge-case rules interpretation / multi-page spell & rule synthesis | Rules / Component Agent | **Scoped LLM (≤10p budget)** | Direct 5p canonical pages or auto Map-Reduce over sifted clusters |
| Scene narration, NPC in-character dialogue, Story/Journey compaction | Narrative / NPC / Story Agent | **Full 10p Budget** | Strict read-only view of verified `MechanicsResult` + sifted lore + NPC dossier |

---

## 3. Unified System Architecture (Big Picture)

```mermaid
flowchart TB
    subgraph CLIENTS["CLIENTS & EXTERNAL AGIS (100% API-FIRST)"]
        HUI["Web UI: /table (Play) | /chat (Rules) | /reader | /graph | / (Studio)"]
        AGIP["External AGI Player (REST + SSE/WS + Scoped Player Token)"]
        AGIS["External AGI Tool Caller (MCP Server / SKILL.md)"]
    end

    subgraph E1["ENGINE 1 — STATIC RULEBOOK BRAIN (BUILT)"]
        PDF["Owned PDFs (PHB, DMG, MM, Modules)"] --> ING["Layout Engine + VLM Cursor + HITL Studio"]
        ING --> CANON["Canonical Page MD + Executable Tables + BoardSpec Maps + Art"]
        CANON --> KG["Static Graph: SQLite + FTS5 + 768-d NumPy + NetworkX (dnd_rules.db)"]
        CANON --> PKG["Stage 3 Package: Pageless Manual, citation_registry.json, Level 1-3 Pyramid"]
    end

    subgraph ORCH["ENGINE 2 — DETERMINISTIC ORCHESTRATOR (src/orchestrator.py)"]
        ACL["Channel & Visibility Firewall (party_all | dm_private | player_helper | dm_only)"]
        SIFT["Universal 5W+H + Theme + Metanym Parser & Graph Sifter/Clusterer"]
        FSM["5-State Deterministic FSM (SCENE -> INTENT -> MECHANICS -> STATE -> NARRATIVE)"]
        TREG["768-d Semantic Tool Registry + Zero-LLM Python Executors"]
        ACL --> SIFT --> FSM
        FSM <--> TREG
    end

    subgraph AGENTS["ROLE-SCOPED AGENTS (INVOKED ONLY WHEN NEEDED)"]
        PH["Player Helper Agent (Spoiler-Free, Sheet/Rules/Map Q&A)"]
        COMP["Mechanic Component Agents (Combat | Magic | Exploration | Social)"]
        DIR["Story Director & Scene Director Agents"]
        NPC["Living NPC Agents (Ephemeral/Persistent Sheet + Dossier + Progress Notes)"]
    end

    subgraph DYN["DYNAMIC CAMPAIGN & HERO MEMORY (SQLite)"]
        HDB["Portable Hero Vault (heroes.db): Cross-Campaign History & Progression"]
        WDB["Campaign World DB (world_state.db): Virtual Sheets, Ephemeral NPCs, Fog-of-War, Channels, Event Ledger"]
    end

    HUI <--> ACL
    AGIP <--> ACL
    AGIS <--> KG
    AGIS <--> PKG
    AGIS <--> TREG
    SIFT <--> KG
    SIFT <--> WDB
    FSM --> PH
    FSM --> COMP
    FSM --> DIR
    FSM --> NPC
    TREG <--> KG
    TREG <--> PKG
    TREG <--> WDB
    TREG <--> HDB
```

---

## 4. The Orchestrator (`DMOrchestrator`) & Complete Agent Breakdown

A common failure mode of multi-agent AI systems is an unstructured "chat room of LLMs" burning tokens, leaking secrets, and contradicting each other. In **gygAIx**, **`DMOrchestrator` (`src/orchestrator.py`) is deterministic Python code** — not an LLM. It owns routing, security isolation, sifting, tool execution, state commits, and budget enforcement, invoking specialized agents strictly as bounded workers.

### 4.1. Orchestrator Responsibilities (100% Deterministic Python)
1. **Channel & Identity Gatekeeping:** Authenticates every incoming message (`human_player`, `agi_player`, `dm_copilot`), verifies channel membership (`party_all`, `dm_private:<player_id>`, `player_helper:<player_id>`, `dm_only`), and attaches a hard `VisibilityContext`.
2. **Universal 5W+H + Theme/Metanym Sifting:** Passes EVERY message through `IntentSifter` (§5) to extract structured `5W+H`, themes, and metanyms, then runs deterministic graph sifting & clustering before touching any LLM.
3. **Zero-LLM Fast-Path Short-Circuit:** If the intent can be answered or executed deterministically without an LLM (e.g., `"What is my HP/AC?"`, `"Roll 1d20+3"`, `"Show my memorized spells"`, `"Move token to Room 2"`, `"View [DMG p. 33]"`), executes directly in Python and returns immediately (`0 LLM calls`, `<50ms`).
4. **Agent Dispatch & Budget Packing:** Routes non-trivial work to the exact single (or staged) agent required, packing ONLY its sifted cluster payload within its token ceiling (`≤1.5k` micro-call or `10-page` narrative budget).
5. **Atomic Ledger & Visibility Fan-Out:** Commits all state deltas atomically to `world_state.db` / `heroes.db`, records an undoable `event_ledger` entry, computes fog-of-war deltas, and fans out channel-appropriate messages/diffs over SSE/WebSocket so each human or AGI receives **only** what they are allowed to see.

### 4.2. Full Agent Cast & Access Boundaries

| Agent | Triggered By | Allowed Context (Enforced by Orchestrator) | Strictly Forbidden From Seeing | Can Mutate World DB? |
| :--- | :--- | :--- | :--- | :---: |
| **Player Helper Agent** (`player_helper`) | `player_helper:<pid>` channel, or pure rules/sheet `QUESTION` in `party_all` | Caller's own virtual sheet, progression, cross-campaign history, caller's explored map, `core_rules` + spoiler-safe revealed module handouts, public chat history | **ALL** DM secrets, unrevealed module keys/traps, NPC hidden agendas/secrets, unexplored fog-of-war, other players' private whispers | **NO** (Read-only) |
| **Story Director Agent** (`story_director`) | Scene transitions, milestone beats, campaign start/end, session recaps | Full campaign `DM Plan`, `Journey Narrative`, module Level 2–3 summaries, active quest/faction states, hero cross-campaign summaries | Raw un-sifted book dumps (strictly bounded to 10-page budget) | **Plan & Narrative slots only** |
| **Scene Director Agent** (`scene_director`) | Room/hex entry, movement, exploration, clock ticks, `NARRATIVE_GENERATION` | Active room/hex module key, `BoardSpec` topology & portals, lighting/clock, active entities, wandering-monster table results, verified `MechanicsResult` | Cannot alter dice/damage numbers from `MechanicsResult` | **Scene/Fog/Clock proposals via Orchestrator** |
| **Combat Agent** (`combat_agent`) | `MECHANICS_RESOLUTION` (`MELEE_ATTACK`, `RANGED_ATTACK`, `INITIATIVE`, `SAVE`, `MORALE`) | Sifted `MECHANICS` combat rules/tables, Attack Matrix, active combatant stats (PC + Ephemeral NPC sheets), campaign house-rule flags | Unrelated lore chapters, NPC long-term plot secrets | **Via validated `propose_state_delta`** |
| **Magic Agent** (`magic_agent`) | `MECHANICS_RESOLUTION` (`CAST_SPELL`, `MEMORIZE`, `DISPEL`, `MAGIC_ITEM`) | Sifted verbatim spell/item rules, caster memorized slots & level, target saves/MR, casting-time/interruption rules | Unrelated chapters | **Via validated `propose_state_delta`** |
| **Exploration Agent** (`exploration_agent`) | `MECHANICS_RESOLUTION` (`SEARCH`, `LISTEN`, `TRAP`, `LOCKPICK`, `LIGHT`, `ENCUMBRANCE`, `TREASURE`) | Sifted exploration rules, room secret/trap keys, active PC class/race abilities (e.g., Elf secret-door detection, Thief skills), treasure tables | Unrelated chapters | **Via validated `propose_state_delta`** |
| **Social & Hireling Agent** (`social_agent`) | `MECHANICS_RESOLUTION` (`PARLEY`, `BRIBE`, `HIRELING`, `REACTION`, `LOYALTY`) | Sifted reaction/loyalty/sage/hireling tables, target NPC disposition & trust score, PC Charisma modifiers | Unrelated chapters | **Via validated `propose_state_delta`** |
| **Living NPC Agent** (`npc_agent`) | Social RP with named NPC, post-event `NPC Agenda Tick` | **Strictly isolated per `npc_id`:** that NPC's own Dossier, Progress Notes, Ephemeral/Persistent Sheet, and ONLY events/dialogue that NPC personally witnessed or was told | Omniscient PC character sheets, private whispers the NPC wasn't present for, other NPCs' secret agendas | **Own `progress_notes`, `trust_score`, `disposition` proposals** |

---

## 5. Universal 5W+H Intent Parsing, Themes, Metanyms & Graph Sifting (`src/intent_sifter.py`)

Every single message entering gygAIx — whether from a human player in public chat, a private DM whisper, a Player Helper question, or an external AGI API request — passes through **`IntentSifter`**. Its job is to turn raw text into a structured semantic fingerprint and **sift + cluster the static & dynamic graphs** so downstream agents receive minimal, surgical context.

### 5.1. Two-Tier Zero-LLM-First Parsing Pipeline

```mermaid
flowchart LR
    MSG["Incoming Message (Public / Private / Helper / AGI)"] --> T1["Tier 1: Zero-LLM Deterministic Parser (<5ms)<br/>Regex + Verb Grammar + Entity Linker + metanyms.json + Theme Lexicon"]
    T1 -->|confidence >= 0.85| OUT["MessageIntent5WH"]
    T1 -->|confidence < 0.85| T2["Tier 2: 4k Micro-LLM Fallback (<1.2s)<br/>gemma4 think=False JSON Mode"]
    T2 --> OUT
    OUT --> SIFT["Graph Sifter & Clusterer (0 LLM calls, <60ms)<br/>1. Visibility Firewall -> 2. 768-d + FTS5 + Theme/Metanym Walk -> 3. Semantic Clustering -> 4. Budget Packing"]
    SIFT --> ROUTE{"Zero-LLM Solvable?"}
    ROUTE -->|YES| PY["Execute Python Tool & Reply Directly (0 LLM calls)"]
    ROUTE -->|NO| AG["Dispatch Tight Sifted Packet to Target Agent"]
```

### 5.2. Canonical `MessageIntent5WH` Schema
```json
{
  "message_id": "msg_00482",
  "channel": "dm_private:player_kyle",
  "intent_class": "COMMAND | QUESTION | SOCIAL_RP | WHISPER | SHEET_QUERY | MAP_QUERY | CITATION_VIEW | OOC_META",
  "five_w_h": {
    "who": {"actor": "pc_kyle", "targets": ["npc_ostler_gundigoot"], "mentioned": ["faction_moathouse_bandits"]},
    "what": {"action": "slip_bribe_and_ask_secret", "mechanic_domain": "social", "entities": ["Rannos Davl", "Moathouse"]},
    "where": {"scene_id": "hommlet:inn_welcome_wench", "map_node": "room_common"},
    "when": {"scope": "immediate_turn", "game_clock": "Day 2, 21:15"},
    "why": {"goal": "uncover_hidden_informant_without_alerting_party"},
    "how": {"method": "stealth_bribe", "resources_offered": ["10 gp"], "stance": "discreet"}
  },
  "themes": ["stealth_intrigue", "social_negotiation", "factions_secrets"],
  "metanyms": ["bribe", "reaction roll", "g.p.", "gold pieces", "innkeeper", "trust"],
  "knowledge_classes": ["MECHANICS", "LORE", "CAMPAIGN_STATE"],
  "parser_tier": "tier1_deterministic | tier2_micro_llm",
  "confidence": 0.92,
  "zero_llm_solvable": false
}
```

### 5.3. Controlled Theme & Metanym Graph Sifting + Clustering
Instead of throwing raw top-20 vector chunks into an LLM prompt, `sift_and_cluster(intent_5wh, visibility_ctx)` executes four deterministic Python steps:
1. **Visibility & Scope Pre-Filter:** Hard-filters candidate nodes from `dnd_rules.db` and `world_state.db` by `active_books`, `knowledge_class` (`MECHANICS` vs. `LORE`), and `visibility_acl` (stripping all `dm_only` / unrevealed module secrets when targeting `player_helper` or player-facing output).
2. **Multi-Signal Seed Retrieval (Static + Dynamic Graphs):**
   - **Static Rules Graph (`dnd_rules.db`):** Hybrid 768-d cosine similarity + FTS5 BM25 over `what + how + metanyms`, boosted by exact `HAS_THEME` (`themes[]`) and `IN_CATEGORY` edges, plus 1-hop expansion along `HAS_TABLE`, `SEE_ALSO`, `HAS_FOOTNOTE`, `CROSS_BOOK_REF`, and UPIR rhetorical edges (`overrides_or_contradicts`, `calculates`, `defines_term_in`).
   - **Dynamic Campaign Graph (`world_state.db`):** Matches `who` (PCs, NPCs, factions), `where` (current scene, adjacent `BoardSpec` rooms), and `themes` against recent `event_ledger` entries, NPC `progress_notes`, and active quests.
3. **Semantic Clustering & Pruning:**
   - Groups candidate nodes into named clusters using graph connected components + theme overlap (e.g., *Cluster A: Reaction & Bribery Mechanics*, *Cluster B: Ostler Gundigoot Dossier & Progress Notes*, *Cluster C: Welcome Wench Scene Key*).
   - Deduplicates overlapping chunks on the same canonical page and scores each cluster by how many `5W+H` slots it satisfies.
   - Drops low-utility clusters completely so unrelated rules/lore never enter the prompt!
4. **Budget-Aware Packet Packing:**
   - **For Micro-Calls (Component Agents / Tool Selection):** Packs only the top 2–4 tool schemas from the 768-d Tool Registry + exact targeted rule/table snippets (`≤1,500 tokens`).
   - **For Narrative / Rules Synthesis:** Packs the top clusters into the **10-Page `gemma4` Budget** (`5p Rules/Lore [Direct or Auto Map-Reduce] + 1p Plan + 1p Journey Narrative + 1p Character Profile + 1p Immediate History + 1p System/Output`).

---

## 6. Virtual Character Sheets, Progression, Cross-Campaign History & NPC Systems

### 6.1. Player Characters: System-Updated Virtual Sheet + Progression + Cross-Campaign History
Character identity is deliberately split into two tables so heroes outlive any single module or campaign:

1. **Portable Hero Profile (`heroes.db` — Cross-Campaign Identity):**
   - `hero_id`, `owner_player_id` (human or AGI), `name`, `race`, `class_name`, `alignment`, `portrait_asset`, `origin_backstory_md`.
   - **`cross_campaign_history_json`:** Structured chronicle of every campaign/module this hero has survived (`campaign_name`, `dates`, `level_span`, `summary_md`, `notable_deeds[]`, `relics_earned[]`, `allies_and_rivals[]`, `titles_and_scars[]`), plus an auto-compacted **1-paragraph Career Summary** players can view anytime or carry into a new campaign!
2. **Active Campaign Virtual Character Sheet (`world_state.db` -> `campaign_characters`):**
   - **System-Updated Only:** Players do not manually edit HP or spell slots during play (DM/Co-Pilot can override with audit log). Every hit, heal, spell cast, purchase, loot pickup, rest, or XP award atomically updates the sheet in Python and recalculates derived fields:
     - Core Abilities (`STR/INT/WIS/DEX/CON/CHA` + 1e sub-modifiers: exceptional STR `18/xx`, hit/dmg adj, AC adj, WIS bonus spells, system shock/resurrection).
     - Combat Stats (`hp`, `hp_max`, `ac_descending`, `ac_ascending`, `thac0_or_matrix_row`, `saving_throws_json`, `equipped_weapons_json`).
     - Magic State (`spellbook_json`, `memorized_spells_json`, `slots_max_json`, `slots_remaining_json`, `active_buffs_json`).
     - Inventory & Encumbrance (`inventory_json`, `coins_json`, auto-computed `encumbrance_gp` OR `strength_slots_used / strength_slots_max` per campaign house rules).
     - Conditions (`poisoned`, `paralyzed`, `bleeding_deaths_door`, `blessed`, `torch_lit`, etc.).
   - **Current Progression Tracker (`character_progression_log`):**
     - Live XP bar (`xp_current / xp_next_level`, `ready_to_level_up: bool`), timestamped XP/milestone ledger (treasure hauled to town, monsters defeated, quest milestones), current campaign quests, faction standings, and session-by-session personal progression log.

### 6.2. NPCs: Ephemeral Character Sheets + Character Dossiers + Progress Notes
Not every tavern bouncer or dungeon goblin deserves a full permanent campaign dossier — until they survive, surrender, or become a recurring foil! gygAIx uses a **two-tier NPC lifecycle**:

1. **Ephemeral Character Sheets (`npc_ephemeral_sheets`):**
   - Spawned **deterministically with 0 LLM calls** from ingested Bestiary (`MM`) stat blocks or DMG NPC generator tables the instant a combat/encounter begins (e.g., `eph_orc_01`, `eph_orc_02`, `eph_town_guard_04`).
   - Tracks full live mechanical state: `hp / hp_max`, `ac`, `hd`, `thac0`, `attacks_json`, `damage_json`, `morale_score`, `saving_throws`, `equipment_loot_json`, `conditions_json`, `map_coords`, `scene_id`, `status (active | fled | surrendered | dead | promoted)`.
   - Automatically compacted/archived when the scene closes — OR **1-click / auto-promoted** to a Persistent NPC if the party spares, interrogates, hires, or forms a rivalry with them!
2. **Character Dossiers (`npcs` — Named / Persistent / Promoted NPCs):**
   - Links to their current mechanical sheet (`stat_sheet_json` + `stats_ref: "gygaix://..."`), plus structured Living NPC persona:
     - `voice_and_mannerisms`, `archetype`, `location_id`, `faction_id`
     - `disposition` (`friendly | neutral | wary | hostile`), `trust_score` (`-5..+5`)
     - `goals[]`, `long_term_aspirations[]`, `hidden_agendas[]`
     - `secrets[]`: each with `{id, fact, reveal_threshold, revealed_to_players[]}` (deterministically gated — NPC agent cannot reveal a secret until `reveal_threshold` is met or DM overrides!)
3. **NPC Progress Notes (`npc_progress_notes`):**
   - Chronological, structured notes automatically appended during `STATE_UPDATE` (or annotated by a human DM Co-Pilot):
     - `{seq, turn_num, scene_id, event_type: "interaction"|"agenda_tick"|"promise"|"betrayal"|"injury"|"location_move", summary, involved_pc_ids[], visibility: "dm_only"|"party_known"}`
   - Feeds directly into `IntentSifter` so when the party meets Ostler Gundigoot three sessions later, the NPC agent sees ONLY Ostler's concise dossier + progress notes (zero context bloat!).

---

## 7. Multi-Channel Chat, Spoiler-Safe Citations & Fog-of-War Maps

### 7.1. Multi-Channel Chat Architecture (`chat_channels` + `chat_messages`)
Every campaign provisions deterministic channels with hard server-side ACLs:

| Channel ID | Participants | Purpose | Mutates World State? | Visibility Rule |
| :--- | :--- | :--- | :---: | :--- |
| `party_all` | All PCs (Human + AGI) + AI DM (+ DM Co-Pilot) | Main adventure table: shared narration, public declarations, combat, group RP | Yes (on `COMMAND`) | Visible to all campaign members |
| `dm_private:<player_id>` | Single PC (`<player_id>`) + AI DM (+ DM Co-Pilot) | Private whispers: scouting ahead, pickpocketing, secret motives, hidden death saves, class/race private senses (e.g., Elf notices secret door) | Yes (private deltas & private fog-of-war) | **Strictly invisible** to all other players & AGIs |
| `player_helper:<player_id>` | Single PC + **Player Helper Agent** | OOC rules lookup, spell browsing, sheet/progression Q&A, tactical "can I do X?" checks | **NEVER** | Private to `<player_id>` (zero DM secrets) |
| `dm_only` | Human DM Co-Pilot + Orchestrator | Backstage DM notes, NPC agenda alerts, 5W+H sifter audit, secret overrides | Yes (DM override) | **Strictly invisible** to all players & AGIs |

*Cross-Channel Handoff:* A private action in `dm_private:pc_thief` that causes an observable public consequence (e.g., triggering a loud alarm trap or slipping out of hiding to backstab an orc) triggers the Orchestrator to emit **two separate, tailored events**: detailed private feedback to `dm_private:pc_thief` AND only the observable result (*"A sudden metallic click echoes from the shadows..."*) to `party_all`!

### 7.2. Player-Viewable Citations & Spoiler-Safe Redaction (`GET /api/v1/citations/view`)
Whenever the DM or Player Helper outputs a citation (`[PH p. 67]`, `[DMG p. 33]`, `[B2 p. 12]`, or `gygaix://book/chapter/slug`), players can click it (or external AGIs can `GET` it) to view the authoritative source right inside the table UI:

- **`book_role == "core_rules"` (`PHB`, player-relevant `DMG` tables/rules):** Returns the exact Canonical Page Markdown, formatted tables, and approved artwork directly from Engine 1.
- **`book_role == "adventure_module"` (`B2`, `T1`, `S1`, etc.):** Enforces a **Deterministic Spoiler-Safe Redaction Filter** before returning to any player/AGI:
  - **Allowed:** Boxed `read_aloud` blocks for visited rooms, `audience="player_handout"` illustrations/letters, revealed room lore unlocked in `world_state.db`, and current Fog-of-War masked map crops.
  - **Redacted / Stripped:** Unvisited rooms, hidden traps/secret doors not yet discovered, DM-only stat blocks/treasure keys, and NPC hidden agendas (replaced with `[Redacted — Unexplored / DM Only]` or omitted entirely).
- **DM Co-Pilot Override:** A human DM can explicitly click **"Push Handout / Reveal Page Slice to Party (or Player)"**, adding an explicit reveal token to `revealed_citations` in `world_state.db`.

### 7.3. Fog-of-War & Explorable Player Maps (`src/fog_of_war.py`)
Directly consumes Engine 1's **`BoardSpec v1`** (`square_grid`, `hex_grid`, `polygon_regions`, `hybrid_composite` + pure-JSON SVG redraws):

- **Three Deterministic Visibility States per Cell / Room / Polygon:**
  1. **`unexplored`:** Never seen. **Server strips all geometry, room titles, portals, and tokens** from the player API payload (not merely CSS-hidden — preventing both browser DevTools peeking and AGI JSON cheating!).
  2. **`explored_memory`:** Previously seen, currently outside line-of-sight/light. Static walls, floor shapes, discovered doors, and player-pinned notes are shown in muted parchment/slate; dynamic monster/NPC tokens are **omitted**.
  3. **`currently_visible`:** Within active light radius (torch `30 ft`, lantern `60 ft`, infravision `60 ft`) and unobstructed line-of-sight through open portals/corridors. Rendered in full clarity with visible PC, ally, and enemy tokens!
- **Per-Party + Per-Player Layering:**
  - Every player's map is computed as `party_shared_explored ∪ personal_explored[player_id]`.
  - If a Thief scouts ahead via `dm_private`, only the Thief's map reveals Rooms `4` and `5` until they rejoin the party and share/report (triggering a 1-click **"Share Scouted Map with Party"** action).
- **Interactive Player Map Controls:** Pull up the map drawer anytime from `/table` (or fetch via API), switch dungeon/overland levels, toggle grid/distances (`BoardSpec` BFS measurements), view discovered room pins, and add player-only tactical annotations.

---

## 8. 5-State Deterministic FSM, Dynamic Tool Registry & Campaign House Rules

### 8.1. The 5-State Deterministic FSM (`src/dm_fsm.py`)
```mermaid
stateDiagram-v2
    [*] --> SCENE_PHASE
    SCENE_PHASE --> SCENE_PHASE: QUESTION / SHEET_QUERY / MAP_QUERY (Player Helper or Zero-LLM — No State Mutation)
    SCENE_PHASE --> INTENT_EXTRACTION: COMMAND / SOCIAL_RP (Public or Private Channel)
    INTENT_EXTRACTION --> MECHANICS_RESOLUTION: 5W+H Intent + Sifted Clusters + Top 2-4 Tools
    INTENT_EXTRACTION --> SCENE_PHASE: Ambiguous / Needs Clarification
    MECHANICS_RESOLUTION --> MECHANICS_RESOLUTION: Bounded Tool Loop (max 6) / Await Player Dice Roll
    MECHANICS_RESOLUTION --> STATE_UPDATE: Verified MechanicsResult Ledger
    STATE_UPDATE --> NARRATIVE_GENERATION: Atomic SQLite Commit + Sheet Recompute + Fog Update + NPC Tick
    NARRATIVE_GENERATION --> SCENE_PHASE: Visibility-Scoped Narrative + Citations + Mechanics Drawer
```

*(Full state contracts: State 1 classifies & short-circuits zero-LLM queries; State 2 retrieves top 2–4 tools from the 768-d Tool Registry; State 3 runs hard legality checks, verbatim rule/table lookups, deterministic or player-prompted dice rolls, and produces an immutable `MechanicsResult`; State 4 atomically commits PC/NPC sheet deltas, fog-of-war updates, NPC progress notes, clock/wandering-monster ticks, and append-only `event_ledger` rows enabling **1-click Undo Turn**; State 5 renders grounded narration strictly within the 10-page `gemma4` budget without altering a single number.)*

### 8.2. Rule-Gated Dynamic 768-d Semantic Tool Registry (`src/dm_tools.py`)
- Every Python game tool registers via:
  ```python
  @dm_tool(
      name="calculate_encumbrance",
      description="Computes character carry weight in gold-piece equivalents (10 gp = 1 lb) and movement penalty.",
      domains=["exploration", "inventory"],
      active_when={"encumbrance_mode": ["gp_weight"]},  # <-- Gated by World House Rules!
  )
  ```
- **Zero-Waste Rule Gating:** When a World loads (or its House Rules change), Python builds that World's **Active Tool Subset** *before* semantic search runs:
  - Any tool whose `active_when` predicate does not match the World's `house_rules` is **excluded from the 768-d tool matrix** for all campaigns in that World.
  - Result: If a World disables coin-weight encumbrance, `calculate_encumbrance` is **never retrieved, never sent in an LLM schema, and never called** (zero wasted tokens, zero accidental RAW bookkeeping).
- Tool descriptions are embedded once at startup with localhost `768-d nomic-embed-text` (`127.0.0.1:11434`, `<100 KB` RAM, `<3 ms` lookup over the active masked subset).
- Core always-on tools: `roll_dice`, `query_rules`, `query_table`, `roll_table`, `query_graph`, `get_character`, `get_hero_history`, `check_capability`, `spawn_ephemeral_npc`, `promote_npc`, `get_npc_dossier`, `append_npc_progress`, `propose_state_delta`, `get_scene_and_map`, `move_entity`, `share_explored_map`, `advance_clock`, `resolve_citation`.

### 8.3. World-Level House Rules Engine (`worlds.house_rules_json`)
**Hierarchy:** **`World` → `Campaigns`**. House rules live at the **World** level (alongside `system_edition`, `core_books[]`, shared world calendar, and cross-campaign factions) so every campaign inside a World plays by the exact same table rules and heroes transfer seamlessly across campaigns without mechanical whiplash. *(Individual campaigns inherit the World's house rules automatically and may optionally declare scoped overrides.)*

Synthesized directly from `turf/design_drafts/house_rules_1e.md` and `house_rules_gen.md`, every World starts from a preset (**`raw_1e`**, **`streamlined_1e`**, **`heroic_modern`**) and lets the DM toggle individual rules. Each rule has **three deterministic effects** in Python: (1) **Tool Gating** in `src/dm_tools.py`, (2) **RAG Override Injection** (attaching a `[WORLD HOUSE RULE OVERRIDE]` banner whenever `IntentSifter` pulls a conflicting RAW rulebook page), and (3) **Virtual Sheet / UI Adaptation**:

| Rule Key | Options (Default in `streamlined_1e`) | Tools Enabled | Tools Disabled (Pruned from Registry) | Sheet / Runtime Effect |
| :--- | :--- | :--- | :--- | :--- |
| **`encumbrance_mode`** | `gp_weight` \| **`strength_slots`** \| `ignore_trivial` | `gp_weight`→`calc_gp_encumbrance`; `strength_slots`→`calc_slot_encumbrance` | `ignore_trivial` prunes **ALL** encumbrance tools (only extreme sanity check) | Virtual sheet shows GP weight, `STR` slots, or hides encumbrance entirely |
| **`light_turn_mode`** | `raw_10min_turns` \| **`abstract_hazard_die`** | `abstract_hazard_die`→`roll_hazard_die` (d6: 1=monster, 2=light flickers, 3=rest) | `raw_10min_turns` timers (`track_10min_torch_turns`) pruned | Replaces minute-by-minute torch graph bookkeeping with room/linger d6 |
| **`minor_consumables`** | `track_all` \| **`ignore_minor`** | `track_special_ammo` (magic/silver only) | `deduct_standard_ammo`, `track_basic_rations` | Sheet omits normal arrows/bolts/rations unless survival arc active |
| **`spell_components`** | `raw_all` \| **`costly_only`** | `check_costly_component` (listed gp/gems/holy water) + town upkeep fee | `check_minor_spell_components` (bat guano, spider webs, etc.) | Magic Agent skips pouch micro-tracking |
| **`xp_mode`** | `raw_per_room` \| **`gp_on_town_return`** \| `milestone` | `milestone`→`award_milestone_level`; `gp_on_town_return`→`bank_town_treasure_xp` | `milestone` prunes `calculate_gp_xp_split` & `award_monster_xp` | Progression bar switches between XP target and Milestone beats |
| **`rest_mode`** | `raw_strict_hours` \| **`abstracted_heroic`** | `take_short_breather` (2/day), `take_camp_long_rest` | `track_watch_hour_schedule` | Streamlines rest recovery without hourly watch math |
| **`initiative_mode`** | `raw_segments` \| **`side_d6`** \| `individual_d20` | `side_d6`→`roll_side_initiative` (with pre-roll spell declaration) | `resolve_weapon_speed_segments`, `calc_casting_segments` | Combat tracker runs clean Side vs. Side order |
| **`ac_display`** | `descending_1e` \| **`ascending_flipped`** | `resolve_attack_ascending` (`d20 + bonus >= AC`) | `lookup_descending_attack_matrix` *(math stays 100% 1e-identical)* | Sheet & dice drawer display intuitive `AC 10..22` |
| **`quick_potions`** | `full_round` \| **`bonus_or_move`** \| `bonus_roll_action_max` | `quaff_potion_quick` | `forfeit_round_for_potion` | Allows drinking healing potions without losing entire turn |
| **`deaths_door_hp`** | `0` (raw instant death) \| **`-10`** (bleed 1 HP/rd) | `tick_deaths_door_bleed`, `stabilize_ally` | — | Sheet shows `-10..0` bleed bar & rescue window |
| **`hidden_death_saves`** | `false` \| **`true`** | Routes death save results strictly to `dm_private:<player_id>` | Suppresses death save count in `party_all` | Enforced by Visibility Firewall (prevents metagaming) |
| **`crunchy_crits`** | `false` \| **`true`** (`max die + normal roll`) | `calc_crunchy_crit` | — | Deterministic Combat Agent damage formula |
| **`cleave_minions`** | `false` \| **`true`** (carry excess dmg to adjacent foe) | `resolve_melee_cleave` | — | Combat Agent auto-checks adjacent enemy on 0 HP kill |
| **`reaction_and_morale`** | `off` \| **`active_2d6`** | `roll_monster_reaction`, `roll_monster_morale` | — | Auto-triggers 2d6 reaction on encounter & morale at first drop / 50% loss |
| **`stat_gen`** | `3d6_strict` \| **`4d6_drop_lowest`** \| `shared_table_array` | `roll_character_stats` (scoped to chosen method) | — | Applied during Hero creation in Hero Vault |
| **`max_hp_level_1`** | `false` \| **`true`** | Sets Level 1 starting HP = max Hit Die + CON adj | — | Prevents Level 1 instant-kill fragility |
| **`free_lv1_feat`** | `false` \| `true` (utility/flavor feats) | `select_lv1_feat` | — | Optional Hero creation step |
| **`i_know_a_guy`** | `false` \| **`true`** (1/arc player NPC contact token) | `invoke_i_know_a_guy` (spawns friendly/neutral NPC + dossier) | Pruned when `false` | Adds `[I Know a Guy (1 left)]` token to player sheet |
| **`no_skill_dogpiling`** | `false` \| **`true`** (proficient/justified only or max 2 / Help) | `check_skill_eligibility` | — | Exploration Agent blocks whole-party Perception spam |
| **`skill_crits`** | `false` \| **`true`** (degrees of success on Nat 20 / Nat 1) | `eval_skill_degree_of_success` | — | Deterministic outcome tier passed to Scene Director |

---

## 9. Open-Door External AGI Interoperability (Two Modes)

gygAIx is designed from day one as an **open, API-first ecosystem** so external AGIs (such as personal autonomous assistants, party-member bots, or research agents) can interact cleanly in two distinct modes:

### 9.1. Mode A — External AGI as a Player (100% API-First Gameplay)
An external AGI plays through the **exact same HTTP + SSE/WebSocket API** that drives the browser UI — authenticated with a scoped **Bearer Token** (`gygaix_tok_<campaign>_<player>`) carrying `role: "agi_player"` and `player_id`:

| Endpoint | Method | Purpose | Visibility / Zero-Cheat Guard |
| :--- | :---: | :--- | :--- |
| `/api/v1/campaigns/{cid}/events` | `GET (SSE)` / `WS` | Live stream of public table messages, own private DM whispers, dice roll prompts, sheet diffs, fog-of-war updates | Server filters stream by `player_id` — zero leakage of DM secrets or other players' whispers |
| `/api/v1/campaigns/{cid}/messages` | `POST` | Submit action, dialogue, whisper, or helper query (`{channel, text, client_turn_id}`) | Passes through `IntentSifter` + `DMOrchestrator` identical to human input |
| `/api/v1/campaigns/{cid}/rolls/{roll_id}` | `POST` | Submit roll trigger/ack in Player-Roll mode | Server verifies roll belongs to `player_id` & executes PRNG (or records trusted tabletop roll) |
| `/api/v1/campaigns/{cid}/sheet` | `GET` | Fetch caller's complete system-updated Virtual Character Sheet & Current Progression | Returns caller's PC only (or public party summary of allies: name, visible status, class) |
| `/api/v1/heroes/{hero_id}/history` | `GET` | Fetch portable Cross-Campaign Character History & career milestones | Owner or authorized campaign DM only |
| `/api/v1/campaigns/{cid}/map` | `GET` | Fetch Fog-of-War masked `BoardSpec` JSON + rendered SVG + visible tokens | Unexplored cells/rooms & hidden tokens physically stripped server-side |
| `/api/v1/campaigns/{cid}/citations/{ref}` | `GET` | View cited rulebook page or spoiler-safe module handout | Applies `book_role` redaction automatically |
| `/api/v1/campaigns/{cid}/helper` | `POST` | Query the spoiler-free Player Helper Agent directly | Zero state mutation; zero DM secrets |

### 9.2. Mode B — Expose `gygAIx` as an External AGI Skill & MCP Tool Server (`src/mcp_server.py` + `skills/gygaix/SKILL.md`)
Any external AGI (Claude, Gemini, OpenClaw/Arlene, local Ollama agent, etc.) can mount gygAIx as an **MCP Server** (stdio or Streamable HTTP `/mcp`) or load its portable **`SKILL.md`** to use the ingested book library, 768-d semantic graph, executable tables, and rules chat as native tools:

| Exposed MCP / REST Tool | Arguments | What It Returns |
| :--- | :--- | :--- |
| `gygaix_list_library` | `book_role?: str` | All ingested books, editions, `book_role`, verification %, chapters, and Level 3 Book Brief summaries |
| `gygaix_search_rules` | `query, book_ids?, themes?, mode="fast"\|"drill_down", top_k=5` | Sifted 768-d + FTS5 + Theme/Metanym hits with 1-hop graph neighbors and `[BOOK p. N]` URIs |
| `gygaix_read_page` | `book_id, page_num, spoiler_safe?: bool` | Canonical Page Markdown, structured tables, visual descriptions, and asset URIs |
| `gygaix_resolve_citation` | `uri_or_ref` (e.g., `gygaix://dmg/hirelings/sages` or `DMG p. 33`) | Verbatim section/table/map payload + deep-link URL |
| `gygaix_query_graph` | `center_id_or_query, edge_types?, depth=1..2` | Typed NetworkX/SQLite subgraph (`RELATES_TO`, `SEE_ALSO`, `HAS_THEME`, `CROSS_BOOK_REF`, `SUMMARIZES`) |
| `gygaix_query_or_roll_table` | `table_query, roll?: bool, row_key?, modifier?` | Deterministic table lookup or PRNG dice roll directly from `tables_executable.json` |
| `gygaix_ask_rules_chat` | `question, book_ids?, session_id?, character_context?` | Full 10-page `gemma4` multi-shot Rules Chat (Direct 5p or Auto Map-Reduce) with grounded citations |
| `gygaix_play_turn` | `campaign_id, channel, message` *(requires player token)* | Executes a live campaign turn via Mode A API |

---

## 10. Dynamic Storage Schemas (Portable Local SQLite, Gitignored)

### 10.1. Worlds & Portable Hero Vault (`workspace/worlds_and_heroes.db`)
- **`worlds`**: `world_id, name, system_edition, core_books_json, house_rules_preset, house_rules_json, active_tools_cache_json, calendar_json, world_lore_md, created_at, updated_at` *(Top-level container holding one or more campaigns that share rules, books, and continuity!)*
- **`players`**: `player_id, display_name, kind ('human'|'agi'), api_token_hash, created_at`
- **`heroes`**: `hero_id, world_id, owner_player_id, name, race, class_name, alignment, portrait_path, backstory_md, career_summary_md, created_at, updated_at`
- **`hero_campaign_history`**: `id, hero_id, world_id, campaign_id, campaign_name, system_edition, level_start, level_end, status ('active'|'completed'|'retired'|'deceased'), summary_md, deeds_json, relics_json, allies_rivals_json, updated_at`

### 10.2. Per-Campaign State DB (`workspace/worlds/<world_id>/campaigns/<campaign_id>/world_state.db`)
- **`campaigns`**: `id, world_id, name, module_books_json, house_rules_override_json, roll_mode ('player'|'auto'), active_scene_id, clock_json, plan_markdown, narrative_markdown, history_summary, created_at, updated_at`
- **`campaign_characters`**: `char_id, hero_id, player_id, name, class_name, level, xp, xp_next_level, abilities_json, hp, hp_max, ac_desc, ac_asc, thac0, saves_json, spellbook_json, memorized_spells_json, spell_slots_json, inventory_json, coins_json, encumbrance_json, conditions_json, current_scene_id, map_coords_json, progression_notes_json`
- **`npcs`**: `npc_id, name, archetype, location_id, faction_id, disposition, trust_score, alive, stat_sheet_json, stats_ref, dossier_json (goals/aspirations/agendas/secrets/voice), promoted_from_ephemeral`
- **`npc_ephemeral_sheets`**: `eph_id, scene_id, template_ref, display_name, hp, hp_max, ac, hd, thac0, attacks_json, morale, conditions_json, loot_json, map_coords_json, status ('active'|'fled'|'surrendered'|'dead'|'promoted')`
- **`npc_progress_notes`**: `seq, npc_id, turn_num, scene_id, event_type, summary_md, involved_pcs_json, visibility_acl, created_at`
- **`scenes` & `fog_of_war`**: `scene_id, book_id, source_uri, board_spec_ref, title, description_dm_md, description_player_md, revealed_citations_json, active_entities_json, loot_state_json`; `fog_state (scene_id, owner_scope ('party'|'player:<id>'), explored_cells_json, visible_cells_json, player_pins_json)`
- **`chat_channels` & `chat_messages`**: `channel_id, kind ('party_all'|'dm_private'|'player_helper'|'dm_only'), allowed_players_json`; `msg_id, channel_id, sender_id, sender_role, raw_text, intent_5wh_json, sifted_clusters_json, mechanics_drawer_json, citations_json, reply_md, created_at`
- **`active_combat`**: `campaign_id, round_num, initiative_order_json, combatants_json, active_effects_json`
- **`event_ledger`**: `seq, turn_num, channel_id, actor_id, visibility_acl, raw_input, intent_5wh_json, tool_calls_json, rolls_json, citations_json, state_before_json, state_after_json` *(append-only — supports 1-click Undo / Rollback!)*

---

## 11. Unified Phased Implementation Roadmap

| Phase | Milestone | Concrete Deliverables | Status |
| :---: | :--- | :--- | :---: |
| **Phase 0** | **Engine 1 — Book Ingestion Studio, Canonical Page MD, 768-d Graph & Stage 3 Manual** | `layout_engine.py`, `book_cursor.py`, `qa_agents.py`, `semantic_index.py`, `book_compositor.py`, `book_summarizer.py`, `studio.html`, `reader.html`, `graph_2d/3d.html`, Canonical Page MD one-way pipe | **DONE** |
| **Phase 1** | **Dedicated `/chat` 10-Page `gemma4` Workbench** | `src/rules_chat.py`, `POST /api/chat`, `tools/chat.html` (5p Direct/Map-Reduce Rules + 4×1p Plan/Narrative/Character/History slots, follow-up query rewriter, clickable `[BOOK p. N]` preview) | **DONE** |
| **Phase 1.5** | **Doc Ingestion Completion & Smarter Bidirectional Pyramid `/chat`** | Finish remaining DMG glitch triage + ingest `ph.pdf` (Players Handbook) & core books; verify full upward `Block/Page -> Section -> Chapter -> Book` Map-Reduce pyramid; upgrade `/chat` with **5W+H + Granularity Intent Router** (`general_list` vs. `specific_drilldown` vs. `compare_contrast` vs. `character_state`) and true downward **`Book -> Chapter -> Page -> Block`** vector/graph drill-down | **NEXT** |
| **Phase 2** | **Deterministic Core — World DB, House-Rule Gating, Virtual Sheets, 5W+H Sifter, Tool Registry & FSM** | `src/world_state.py` (`worlds_and_heroes.db` + `world_state.db` + Event Ledger + Undo + Virtual PC & Ephemeral NPC Sheets), `src/intent_sifter.py` (Tier 1 Zero-LLM + Tier 2 Micro-LLM 5W+H/Theme/Metanym + Graph Sifter/Clusterer), `src/dm_tools.py` (World House-Rule-Gated 768-d Tool Registry), `src/dm_fsm.py` + `src/orchestrator.py` | **PLANNED** |
| **Phase 3** | **Multi-Channel Table UI, Player Helper, Spoiler-Safe Citations & Mechanic Agents** | `tools/table.html` (Public + Private DM Whisper + Player Helper tabs + Live Virtual Sheet + Hero Progression/History modal + Cited Page Drawer with `book_role` redaction), Combat/Magic/Exploration/Social Component Agents, `LORE` vs. `MECHANICS` graph tagging | **PLANNED** |
| **Phase 4** | **Living NPC Agents, Dossiers/Progress Notes & Fog-of-War Maps** | `src/fog_of_war.py` (`BoardSpec` 3-state per-party/per-player fog + interactive Map Drawer + Scout Sharing), Living NPC Dossiers + Ephemeral→Persistent promotion + Progress Notes, Story/Scene Directors auto-maintaining 1p Plan & 1p Journey Narrative | **PLANNED** |
| **Phase 5** | **Open External AGI Ecosystem (REST/SSE Player API + MCP Server / `SKILL.md`)** | Scoped player bearer tokens, `/api/v1/campaigns/...` SSE/WS play endpoints, `src/mcp_server.py` (stdio + HTTP MCP) & portable `skills/gygaix/SKILL.md` exposing books, graphs, tables, and rules chat to any external AGI | **PLANNED** |

---

## Appendix A — Engine 1 Architecture Reference & ADRs (001–010)

*(Preserved concisely from archived `turf/SPEC_v1_engine1.md` so this Master Spec is 100% self-contained.)*

### A.1. Engine 1 Contracts Consumed by Engine 2
1. **Semantic Rules Graph (`knowledge/dnd_rules.db`):** SQLite + FTS5 BM25 + 768-d NumPy cosine + NetworkX (`search_rules(mode="fast"|"drill_down")`, Level 0 chunks + Level 1–3 Map-Reduce Pyramid, `library_catalog.json`).
2. **Canonical Page Store (`workspace/<book_id>/pages_decoded/decoded_p-*.json`):** Single source of truth via `get_effective_page_blocks()` and `render_page_markdown()`, honoring manual `canonical_markdown` edits.
3. **Executable Tables (`package/data/tables_executable.json` + `tables.json`):** GFM Markdown + structured rows/headers/footnotes + dice range metadata.
4. **Deep-Link Citation Registry (`package/citation_registry.json`):** Bidirectional `gygaix://` URI ↔ pageless manual `#slug` ↔ print page ↔ `dnd_rules.db` node ↔ media assets.
5. **Spatial Maps (`BoardSpec v1`):** `square_grid` (implemented in `src/map_grid_extractor.py`) + roadmap topologies (`hex_grid`, `polygon_regions`, `track`, `point_to_point`, `hybrid_composite`) with pure-JSON SVG redraw & BFS corridor graph.

### A.2. Architecture Decision Records (ADRs 001–010)
- **ADR-001 (Split-Host Ollama & `think: false`):** Heavy VLMs/LLMs (`olmocr2:7b-q8`, `gemma4:latest`) on `192.168.0.9:11434` with `think: false` and `1400px` universal crop clamp; lightweight 768-d embeddings (`nomic-embed-text:latest`) exclusively on `127.0.0.1:11434` (~50–77 ms search); Draw Things on `192.168.0.9:7860`.
- **ADR-002 (Dense Vectors vs. Graph Taxonomy):** Keep 768-d embeddings sharply focused on rule semantics (`Title + Breadcrumb + Intent + Metanyms + Content`); store `IN_CATEGORY`, `HAS_THEME`, `INDEXED_UNDER`, `CROSS_BOOK_REF` in SQLite/NetworkX for zero-noise hard scoping.
- **ADR-003 (Section/Ruling-Line Grouping + Indentation + Dot-Leader Compression):** Geometric indent/dot-leader detection before VLM calls; header-pinned slicing for tall tables (`<=560px` slices for wide tables `>=1100px`) and zero-HTML-leak guards.
- **ADR-004 (Recursive Quadtree Map Encoding):** 3-pass resilient visual encoder (`1280px` FSM → depth-2 overlapping Quadtree → `960px` ASCII fallback) paired with `.webp` originals.
- **ADR-005 (Per-Book Reference Corpus):** `corpus_refs.json` shares verified Glossary/Index metanyms across same-edition books without cross-system bleed.
- **ADR-006 (Orthogonal GameBoard Abstraction):** `topology × representation × usage_intent` generalizes RPG dungeon maps to arbitrary grids, hexes, territories, tracks, and cards (`BoardSpec v1` / `CardDeckSpec v1`).
- **ADR-007 (Proposal-Driven Page Rationalizer):** `gemma4` supplies semantic QA judgment while OpenCV supplies exact pixel geometry; human-confirmable patches couple directly to incremental `Decode Changed`.
- **ADR-008 (Dual-Speed Retrieval & Book-Role Pyramid):** Level 0 Fast Lane (~60 ms) + Book-Role-aware (`core_rules`, `adventure_module`, `bestiary`, `setting_supplement`, `board_card_game`) Level 1–3 SHA-256 hash-cached Map-Reduce Pyramid + Level 4 Library Catalog.
- **ADR-009 (Deterministic Pageless Manual & 2D/3D Graph Explorers):** 98% copy-paste chapter manual (`src/book_compositor.py`), `citation_registry.json`, and 2D/3D interactive Force-Tension / DAG / 768-d Semantic Cloud graph views.
- **ADR-010 (One-Way Canonical Page MD Pipe, 2026-12-03):** Treat page transcription as a clean one-way pipe (`Layout Blocks → Canonical Page MD → 768-d Vector DB / tables.json / Stage 3 Manual`). Manual raw edits set `human_edited_markdown=True`; subsequent block edits/re-OCRs trigger a 3-choice protection modal (`Patch / Keep / Reset`), paired with fuzzy duplicate-header deduplication and 1-click `Merge Tables`.
- **ADR-011 (Clean Verbatim Embeddings & Query-Time Only Normalization, 2026-12-04):** Do NOT stuff static boilerplate synonym/metanym lists into stored block or summary embeddings (which causes cosine hubness and blurs sibling rules). Embed pure verbatim semantics (`Title + Breadcrumb + Intent + Content`), keep abbreviation/ordinal expansion strictly at query time, and store author-curated back-of-book Index `see` aliases purely as graph redirect edges.
- **ADR-012 (Factoid Clusters + Typed `5W+1H` Edges Over Coarse Category Bloat, 2026-12-04):** Avoid adding more high-degree coarse category/theme hubs (`degree 500–900`). Instead, connect atomic Factoid Clusters via low-degree, content-agnostic typed **`5W+1H` edges** (`WHO`, `WHAT`, `WHERE`, `WHEN`, `WHY`, `HOW`) derived structurally from breadcrumbs, `property_list` key-value pairs, table intent, and cross-references, plus structural adjacency edges (`NEXT_ON_PAGE`, `RELATES_TO`, `SUMMARIZES`). Unifies Engine 1 static manuals and Engine 2 dynamic campaigns under one graph grammar.
- **ADR-013 (Stage-0 TOC/Index/Table-List Structural Corridor & Multi-Query Heat-Based Chunks, 2026-12-04):** Use author-curated TOCs, Lists of Tables, and Back Indices as a deterministic Stage-0 Structural Corridor; decompose multi-part queries by role into targeted sub-queries; inject **heat** onto atomic blocks via multi-signal retrieval (Corridor + `5W+1H` GraphRAG + 768-d Vector RAG + BM25 + decaying multi-turn thermal heat), diffuse heat 1 hop across structural/`5W+1H` edges (`decay=0.55`) so headers/footnotes travel with hot blocks while cold adjacent columns stay at `0.0`, and pack the hottest contiguous block spans within the 5-page Rules budget.
- **ADR-014 (Content-Agnostic Structural Block Normalizer, 2026-12-04):** Apply purely structural, book-agnostic post-OCR normalizations (`src/block_normalizer.py`) with zero domain regexes: 1/2-column `Key: Value` blocks → `role="property_list"` (`**Key:** Value` one per line + `structured_kv` glued to parent entity chunk), hanging-indent lists misclassified as `table` → `role="list"`, space-aligned borderless tables → GFM pipes, and column-count-matched detached table headers re-attached automatically.
- **ADR-015 (Sparse Inhibitory / Tension Graph & Signed Lateral Inhibition, 2026-12-04):** Pair excitatory retrieval signals (vectors, BM25, `5W+1H`, `NEXT_ON_PAGE`) with sparse, book-agnostic **inhibitory synapses** modeled after cortical center-surround (**Mexican-Hat**) lateral inhibition — strictly sparse (never $O(N^2)$) and placed only where false-positive attraction is dangerous:
  1. **`DISJOINT_SIBLING`:** Auto-learned sibling cliques from any manual's TOC subsections, shared parent header partitions (`WHO` siblings), and ordinal `HOW:level` partitions — replacing hardcoded rival-class dictionaries completely.
  2. **`CONTRASTS_WITH`:** Sparse homonym/surface-collision tension edges between nodes in disjoint TOC chapters that share a collision token (`missile`, `turn`, `charge`) with low body overlap, enabling winner-take-all disambiguation.
  3. **`OVERRIDES` / `INHIBITS`:** Direct inhibitory links for World House Rules suppressing contradicted RAW rules/tools, and mechanical exceptions/immunities (*"Specific beats General"*).
  During retrieval (`src/heat_retriever.py`), Pass 1 spreads excitatory heat (`+w`), then Pass 2 fires lateral inhibition (`-α·w`) along active inhibitory edges to carve crisp contrast before packing the 5-page budget.
- **ADR-016 (Zero-Regex LLM-First + Local 768-d Vector Fallback 5W+1H Intent Router, 2026-12-04):** Eliminate hardcoded domain phrasing regexes, class lists, and synonym tables from `src/chat_intent.py`. Primary routing (`llm_5w1h`) runs a fast micro-LLM JSON call (`gemma4:latest`, `think=False`, short busy-aware timeout) dynamically grounded with the active books' learned `WHO` and `HOW:level` concepts from SQLite. Whenever the `.9` LAN LLM is busy (e.g., active Studio OCR/QA job detected via `JOBS.snapshot().running` or timeout), routing seamlessly falls back in ~35ms to the local `127.0.0.1:11434` `nomic-embed-text:latest` 768-d embedder (`local_vector_5w1h`) via cosine similarity against 5 domain-neutral intent prototypes and the books' cached learned `WHO`/`HOW:level` concept vectors.
- **ADR-017 (Adaptive Model-Sticky LLM Worker Pool & Opt-In "Phone a Friend" Overflow, 2026-12-04):** Coordinate LLM/VLM/embedding workloads across heterogeneous workers (`lan_9`, `localhost`, and optional opt-in Gemini API `phone_a_friend`) via `src/llm_pool.py` to prevent VRAM thrashing and utilize idle local compute:
  1. **Model-Affinity Stickiness:** Track each host's currently loaded model(s) (via `/api/ps` + active reservations) and queue depth. Interactive requests (`P0`) preempt background batch work (`P2`) on the same hot model (`0s` swap), whereas cross-model requests (e.g., `gemma4` chat while `.9` has `olmocr2` pinned for batch OCR) spill over to idle `localhost` (`gemma3:12b` / `gemma2:2b`) instead of evicting VRAM.
  2. **Vector-First Reservation on `localhost`:** Embedding batches (`P1_EMBED` on `nomic-embed-text`) hold priority reservation on `localhost`; when no vector work is pending, `localhost` lends its worker slot to interactive chat, intent routing, or parallel batch QA/summarization.
  3. **Opt-In "Phone a Friend" Cloud Overflow:** Strictly opt-in via `GEMINI_API_KEY` + `PHONE_A_FRIEND_ENABLED=true` (reusing Arlene's safety guardrails: hourly budget cap, cooldown circuit breaker on `429`/5xx, and outbound secret redaction). Fires only as an overflow valve when local + LAN workers are saturated or explicitly requested, with live `/api/pool/status` telemetry.
