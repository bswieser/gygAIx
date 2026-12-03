# **AI Dungeon Master: Engine & Game Loop Architecture**

To move from a static Knowledge Graph to an interactive DM, we need a system that can manage state, route actions, and orchestrate tools. The core architecture is a **Finite State Machine (FSM)** powered by an Agentic Graph Framework.

## **1\. The User Journey (The Game Loop)**

From the player's perspective, the interaction must feel seamless and conversational, even though a complex multi-step FSM is running underneath.

1. **Scene Setting:** The DM describes the current environment, pulling static lore from the Knowledge Graph and dynamic entities (monsters, NPCs) from the Session State database.  
2. **Player Deliberation:** Players chat with each other (and optionally ask the DM clarifying questions like, "How high is the ceiling?").  
3. **Action Commitment:** Players state their definitive actions (e.g., "I cast Fireball at the Goblin" or "I search the desk").  
4. **DM Resolution:** The DM pauses narrative generation. It calculates intent, looks up necessary rules, requests dice rolls from the players (or rolls them internally), and calculates math (saving throws, damage).  
5. **State Progression:** The DM updates the dynamic database (Goblin HP drops to 0, spell slot expended).  
6. **Narrative Delivery:** The DM describes the epic outcome of the mechanics and sets the next scene. Loop restarts.

## **2\. The Finite State Machine (The DM Brain)**

The overarching flow requires an FSM. Large Language Models cannot maintain this loop reliably through prompting alone; they must be orchestrated by a state graph.

### **State 1: SCENE\_PHASE (Idle / Gather Inputs)**

* **Trigger:** The game starts, or the previous resolution has finished.  
* **Action:** The system listens to the chatbox. It uses a lightweight router LLM to classify player inputs into two buckets:  
  * *Conversational/Clarifying:* "What color are the curtains?" \-\> DM answers directly via RAG without progressing the game state.  
  * *Action-Oriented:* "I attack the Orc\!" \-\> State transitions.  
* **Transition:** Once all players have committed actions, or a significant action forces an immediate response, move to INTENT\_EXTRACTION.

### **State 2: INTENT\_EXTRACTION (Decide Next Steps)**

* **Trigger:** Player actions are locked in.  
* **Action:** A prompt translates natural language into discrete, programmatic game intents.  
  * *Input:* "I swing my broadsword at the Orc's head\!"  
  * *Output Intent:* {"action": "MELEE\_ATTACK", "actor": "Player1", "target": "Orc\_01", "weapon": "Broadsword"}  
* **Transition:** Move to MECHANICS\_RESOLUTION.

### **State 3: MECHANICS\_RESOLUTION (Perform Next Steps)**

* **Trigger:** Intents are parsed.  
* **Action:** The system executes a programmatic decision tree based on the extracted intent. This is where your Phase 2 "Look-up Tools" come in.  
  *   
    1. Query Graph/DB: Get Player1 Stats, Broadsword Stats, Orc\_01 AC.  
  *   
    2. System prompts the UI to ask the player for a d20 roll (or uses a PRNG script to roll it).  
  *   
    3. Evaluate against the rules engine.  
* **Transition:** Once the math is done and outcomes are calculated (Hit/Miss, Damage), move to STATE\_UPDATE.

### **State 4: STATE\_UPDATE (Progress Game State)**

* **Trigger:** Mechanics are resolved.  
* **Action:** Update the dynamic session database. Deduct HP, move coordinates, remove items from inventory, change NPC status to "Hostile" or "Dead".  
* **Transition:** Move to NARRATIVE\_GENERATION.

### **State 5: NARRATIVE\_GENERATION**

* **Trigger:** Database updated.  
* **Action:** The system synthesizes the math and the state changes into a compelling narrative response using a high-parameter LLM.  
  * *System Prompt:* "Player rolled 18\. Hit Orc. 12 damage. Orc is dead. Describe this dramatically."  
* **Transition:** Move back to SCENE\_PHASE.

## **3\. The Tech Stack for Implementation**

To implement this programmatic flow while maintaining local compute and your existing graph setup:

### **Orchestration: LangGraph**

Instead of standard sequential chains (LangChain) or autonomous unstructured agents, use **LangGraph** (or AutoGen). LangGraph allows you to define cyclical graphs and strict state machines in Python. Each step of the FSM becomes a "node" in LangGraph, and the transitions are "conditional edges."

### **Dual-State Memory Management**

Your DM needs two brains working in tandem:

1. **Static Memory (The Rulebook):** Your existing NetworkX/Neo4j Semantic Graph. The DM queries this (GraphRAG) when it needs to remember how "Cover" works or the history of "Neverwinter".  
2. **Dynamic Memory (The Campaign State):** A lightweight SQL or NoSQL database (like SQLite or Redis). This stores the current state of the world: Character Sheets, NPC HP, current room, inventory.

### **Tool Calling & Routing (Ollama / Llama 3\)**

The transitions in your FSM require an LLM capable of robust **Function/Tool Calling**.

* When in INTENT\_EXTRACTION, the LLM must be constrained to output specific JSON functions (e.g., initiate\_combat(target="orc")).  
* Using Llama 3 (via Ollama) coupled with a library like **Instructor** or LangChain's structured output parsers will ensure the FSM doesn't crash due to a hallucinated function call.