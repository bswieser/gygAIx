# **AI DM: Dynamic Tool Registry & External Execution**

With a strict 4096-token limit, the AI Dungeon Master cannot hold the rulebook, the campaign state, and the list of available tools in its context simultaneously.

To solve this, we must build a **Semantic Tool Registry**. The LLM will only ever see the *descriptions* of the 2 or 3 tools it needs at that exact moment, rather than the entire library.

## **1\. The Tool Library (External Python Functions)**

First, we define a set of core Python tools in our LangGraph environment. These are the hardcoded "skills" the DM can use to interact with the parsed knowledge graph and database you built in Phase 1 & 2\.

* roll\_dice(notation: str) \-\> str: Executes standard PRNG (e.g., roll\_dice("2d8+3") returns "14").  
* query\_table(table\_name: str, lookup\_value: str) \-\> str: Queries the SQLite database of extracted manuals (e.g., query\_table("weapons", "broadsword") returns {"damage": "1d8", "type": "slashing"}).  
* query\_graph(entity: str, relation: str \= None) \-\> str: Queries the NetworkX semantic graph for lore or relationships (e.g., query\_graph("Goblin", "WEAKNESS") returns "Fire").  
* update\_state(entity: str, attribute: str, value: int) \-\> str: Updates the dynamic session database (e.g., update\_state("Goblin\_01", "HP", \-14)).

## **2\. The Semantic Index (The "Tool Menu")**

The LLM needs an index to know these tools exist and when to use them. During the "Session Zero" initialization, or as part of system setup, we create a lightweight Vector Store (using ChromaDB or FAISS locally) containing **Tool Schemas**.

Each entry in the index contains:

1. **Tool Name:** query\_table  
2. **Description (Optimized for Semantic Search):** "Use this function to look up statistics, rules, armor classes, weapon damage, or item costs from the game manuals."  
3. **JSON Schema:** The exact parameters required to call it.

## **3\. The Execution Flow (Solving the 4k Bottleneck)**

We inject this registry into State 2 of our FSM (INTENT\_EXTRACTION). Here is how we keep the context window tiny:

**Step A: Intent Routing (Semantic Search)**

* Player says: *"I swing my broadsword at the goblin\!"* (Context size: 10 tokens)  
* Before hitting the LLM, the Python script uses a lightweight, local embedding model (like all-MiniLM-L6-v2) to embed the player's text.  
* It searches the Semantic Index and retrieves the top 2 relevant tools. (Result: roll\_dice and query\_table).

**Step B: Context Assembly & Tool Calling**

* The system builds a prompt for the Ollama model:  
  *"Player action: 'I swing my broadsword at the goblin'. You have access to the following tools: \[JSON Schema for roll\_dice, JSON Schema for query\_table\]. Output the JSON required to execute the necessary tools."* (Context size: \~150 tokens)  
* The LLM outputs: {"tool": "query\_table", "args": {"table\_name": "weapons", "lookup\_value": "broadsword"}}.

**Step C: External Execution**

* The LLM pauses. The Python LangGraph node intercepts the JSON.  
* Python executes query\_table against the SQLite database.  
* Python gets the result: {"damage": "1d8", "type": "slashing"}.

**Step D: Iterative Loop (Math outside the context)**

* Python feeds the result back to the LLM: *"Broadsword does 1d8 slashing. Next step?"*  
* LLM outputs: {"tool": "roll\_dice", "args": {"notation": "1d8"}}.  
* Python rolls a 6\.

**Step E: Narrative Resolution**

* Only the final synthesis goes to the NARRATIVE\_GENERATION state.  
* *Prompt:* *"Player hit goblin with broadsword for 6 slashing damage. Describe it."* (Context size: \~50 tokens).

## **4\. Why this fits your architecture**

1. **Zero Hallucinated Rules:** The LLM isn't trying to remember how much damage a broadsword does (which it might get wrong). It is forced to look it up in your structured data.  
2. **Context Efficiency:** You never pass the 4k limit because you are only passing tiny JSON schemas and tiny JSON answers back and forth. The heavy lifting (the databases, the graphs, the rulebooks) stays entirely in Python.  
3. **Extensibility:** If you want to add a "weather system" to your game, you just write a Python get\_weather() function, embed its description into the index, and the DM instantly knows how to use it without you changing the core logic.