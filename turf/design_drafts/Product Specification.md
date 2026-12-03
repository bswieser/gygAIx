# **Product Specification: "Project DM-Graph"**

## **1\. Product Vision**

To provide a seamless, fully autonomous AI Dungeon Master that accurately simulates a tabletop RPG experience. Unlike generic AI chatbots that hallucinate game mechanics, this product reads, understands, and strictly enforces the rules exactly as written in published TTRPG manuals and adventure modules.

## **2\. Core Tenets**

* **The Rules are in the Books:** The AI uses the source text to interpret and enforce rules. It does not invent mechanics.  
* **No Blended Context:** Strict separation of data. The AI will not mix rules from unsupported systems or hallucinate lore outside the ingested campaign modules.  
* **Living NPCs:** Non-Player Characters are not just text generators; they are agents with hidden secrets, long-term aspirations, and personal agendas.

## **3\. Target Audience**

* Solo TTRPG players looking for a dynamic DM.  
* Existing DMs who want a "co-pilot" to manage complex rules, tables, and NPC background tasks.  
* Players who want to learn a new game system through guided, interactive narrative.

## **4\. Key Features**

### **4.1. "Smart Manual" Importer**

* **Feature:** Users can upload PDFs of their rulebooks (Player Handbooks, DM Guides, Modules).  
* **Functionality:** The system automatically extracts chapters, indexes, lore, and mechanical tables. It differentiates between flavor text and actionable rules (e.g., turning a process into a decision tree).  
* **Benefit:** Eliminates manual data entry; supports potentially any tabletop system with a written PDF.

### **4.2. Cross-Reference (XREF) Engine**

* **Feature:** Global semantic search across all ingested books.  
* **Functionality:** Uses semantic graphs and cosine similarity. If a player asks, "How does grappling work?", the system instantly cross-references the Player's Handbook and presents the exact rule and table.

### **4.3. The DM Chat Interface**

* **Feature:** The primary user interface for playing the game.  
* **Functionality:** Mimics the flow of a real game via a distinct "Ask/Command" UI.  
  * *Questions* yield direct answers from the lore/rulebook.  
  * *Commands* trigger state progression, where the DM rolls on random event tables, calculates mechanics, and pushes the narrative forward.

### **4.4. Campaign & Narrative Continuity Manager**

* **Feature:** Long-term memory and session tracking.  
* **Functionality:** The AI tracks the "guided narrative" of an adventure module while seamlessly blending in random events generated from book tables. It ensures past actions influence future NPC behaviors.

## **5\. User Journey**

1. **Setup:** User uploads a base Rulebook and an Adventure Module PDF.  
2. **Processing:** The system takes a few minutes to clean the text via LLM, rebuild tables, and generate the Semantic Knowledge Graph.  
3. **Character Creation:** User inputs their character sheet.  
4. **Gameplay:** User types "I walk into the tavern and look for the barkeep."  
5. **Execution:** \* The *Scene Director* loads the Tavern context from the graph.  
   * The *NPC Agent* (Barkeep) is loaded with its hidden agenda.  
   * The DM outputs the narrative response and waits for the next Player Input (Question or Command).