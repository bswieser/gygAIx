# **System Design Document: AI Dungeon Master & Manual Ingestion Engine**

## **1\. Overview**

This document outlines the architecture for an AI-driven Dungeon Master (DM) system designed to ingest, process, and execute Tabletop Roleplaying Game (TTRPG) rulebooks and adventure modules. The system is split into two primary pipelines: a **Document Ingestion & Extraction Engine** that converts PDFs into a highly structured Semantic Knowledge Graph (KG), and an **AI DM Runtime** that utilizes this graph to facilitate a game session using a multi-agent architecture.

## **2\. Ingestion & Extraction Architecture**

The goal of this pipeline is to parse complex manuals, differentiating between "Lore" (context/narrative) and "Mechanics" (tables, processes, rules).

### **2.1. Document Processing Pipeline**

* **Ingestion:** Import PDFs and split into individual pages at 300 DPI (using tools like Apache PDFBox).  
* **Base Extraction:** Utilize Docling to perform initial OCR and structural scaffolding.  
  * *Outputs:* JSON representations, extracted images, and raw/original OCR text.  
* **Refinement & Classification (LLM/VLM Integration):**  
  * **Vision-Language (VL) Processing:** Reduce image dimensions (e.g., 25% scale or fixed x,y) for efficient VL model inference to classify diagrams, maps, and illustrations.  
  * **Text Cleanup:** Pass raw OCR text through a lightweight LLM (e.g., Google Gemma) for formatting and error correction.  
  * **Table Reconstruction:** Programmatically piece tables back "together", mapping relationships (rows \-\> label/value; columns \-\> headers; indices \-\> lookup by key).  
* **Semantic Structuring:**  
  * Identify boundaries (Note: Content and sections can span multiple pages).  
  * Extract standard book elements: Chapter lists, Indices, Table of Contents, and Appendices.  
  * Generate a Page/Section Summary and base Knowledge Graph (KG) triples.

### **2.2. Ontology & Knowledge Graph (KG)**

The parsed data is encoded into a semantic graph focusing on topologies (serial vs. parallel) and entity relationships.

* **Nodes (Entities):** Tools, Processes, Identities/Entities, Topics, Themes, Subjects.  
* **Edges (Relationships):** HAS\_A, IS\_A, USES\_A, RELATES\_TO, CALCULATES.  
* **Classification:** Nodes are strictly typed as either LORE (context) or MECHANICS (extractable processes, tables, decision trees).

## **3\. Runtime Engine Architecture (The AI DM)**

The runtime engine utilizes semantic graphs and cosine similarity to map subjects to exact book references, fulfilling the core mandate: *"The rules are in the books."*

### **3.1. Interaction Model: Finite State Machine (FSM)**

The core interaction loop between the Player and the AI DM operates as a Finite State Machine:

* **Trigger:** Player asks a question OR gives a command.  
* **Branch A (Information):** DM *Answers* (lookups, rule clarifications).  
* **Branch B (Action):** DM *Progresses* (advances game state, resolves mechanics, triggers events).

### **3.2. Multi-Agent System**

To mimic a human DM, the system relies on specialized autonomous agents:

* **Story Director Agent:** Manages overarching campaign continuity, guided narratives, and merges "walkthroughs" with emergent gameplay.  
* **Scene Director Agent:** Manages immediate local events, random encounters, and environmental context.  
* **Specialized Component Agents:** Dynamically instantiated agents based on specific mechanics identified from the manual (e.g., a "Combat Resolution Agent" or "Magic System Agent").  
* **NPC Agents:** Autonomous entities operating strictly within their character dossiers. They possess individual:  
  * Goals & Agendas  
  * Aspirations  
  * Secrets

## **4\. Data Storage & Formats**

* **Raw Outputs:** Markdown (MD), CSV (for tables), YAML (for Q\&A/metadata).  
* **Vector Database:** Embeddings for textual rules and lore to allow for cosine similarity search across cross-referenced materials (Player Handbook, DM Guide, Modules).