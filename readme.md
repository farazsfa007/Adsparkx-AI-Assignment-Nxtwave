```markdown
# 🤖 Persona-Adaptive Customer Support Agent

[cite_start]An intelligent, enterprise-grade customer support agent built with Python, Streamlit, and the Google GenAI SDK[cite: 10, 149, 170]. [cite_start]The system automatically classifies incoming customer inquiries into distinct communication archetypes, retrieves authoritative context from a local vector knowledge base (RAG), adapts its vocabulary and response tone to match the customer's persona, and automatically flags sensitive issues for human-in-the-loop escalation[cite: 13, 16, 22, 24].

---

## 🛠️ Tech Stack

* [cite_start]**Language:** Python 3.12+ [cite: 143]
* [cite_start]**LLM & Orchestration:** Google GenAI SDK (`gemini-2.5-flash`) [cite: 149]
* [cite_start]**Embedding Model:** Google GenAI Embeddings (`gemini-embedding-2`) [cite: 160]
* [cite_start]**Vector Database:** ChromaDB v0.4.0+ (Local Persistent Storage) [cite: 165]
* [cite_start]**Document Chunking:** LangChain Text Splitters [cite: 154]
* [cite_start]**PDF Parsing:** PyPDF [cite: 28]
* [cite_start]**User Interface:** Streamlit Framework [cite: 170]

---

## 📐 System Architecture Diagram


```

[User Query] ──> [Persona Classifier] ──> [Persona Tag: Tech/Frustrated/Exec]
│
▼
[Vector Database] ──> [Similarity Search] ──> [Top-K Chunks]
│
▼
[Adaptive Prompt Engine] ──> (Safety/Escalation Check)
│                                  │
│ (Sufficient Info Found)          │ (Confidence Low / Sensitive Issue)
▼                                  ▼
[Generate Adaptive Response]         [Escalate to Human Agent]
│
▼
[Generate Handoff JSON]

```

---

## 🎯 Customer Persona Detection Strategy

[cite_start]The system reads the linguistic profile, tone, emotional indicators, and precise intent of incoming customer messages to enforce one of three distinct behavioral personas[cite: 13, 17, 39]:

1.  [cite_start]**Technical Expert:** Triggered by programming syntax, API endpoints, status logs, or granular implementation parameters[cite: 43, 44].
2.  [cite_start]**Frustrated User:** Characterized by emotional adjectives, multiple exclamation points, demands for refunds, or explicit high-urgency language[cite: 50, 52, 103].
3.  [cite_start]**Business Executive:** Identified by outcome-focused syntax, operational efficiency requests, timelines, and ultra-short conversational configurations[cite: 57, 58, 59].

### Prompt Design & Structural Enforcement
Persona classification is abstracted as a deterministic data routing layer rather than a casual chat session. By passing a custom `response_schema` directly into the Gemini model via Structured Outputs, the system bypasses markdown filler and returns a predictable JSON payload:
```json
{
  "persona": "Technical Expert | Frustrated User | Business Executive",
  "confidence": 0.95,
  "reasoning": "Detailed breakdown of conversational indicators."
}

```

---

## 📚 RAG Pipeline Design

### 1. Document Ingestion & Multi-Format Parsing

The pipeline reads plain text (`.txt`), markdown configurations (`.md`), and geometric portable files (`.pdf`) out of the local `/data` workspace using specific file-stream readers and `pypdf` extraction engines.

### 2. Strategic Chunking Strategy

Documents are sliced into discrete segments using the `RecursiveCharacterTextSplitter`:

* **Chunk Size:** 500 characters
* **Chunk Overlap:** 50 characters
This ensures that contextual boundaries (such as a multi-line terminal error example or a sequential step) are not bisected mid-sentence during vector index layout.

### 3. Embeddings & Search Vector Space

Text snippets are mapped into a multi-dimensional semantic vector grid via the native `gemini-embedding-2` layer. Real-time similarity queries compute the geometric metric boundaries using **Cosine Distance**. The `top-3` matching chunks are extracted along with source meta-tags to prevent any possibility of model hallucination.

---

## 🚨 Escalation Logic & Human Handoff Triggers

The application integrates deterministic boundary rules alongside semantic AI filters to detect when a machine can no longer safely mitigate an issue:

* 
**Configurable Confidence Threshold:** If the highest similarity score matched in the vector database falls below a threshold score of `0.45`, the agent triggers safety flags rather than risking a hallucinated guess.


* 
**Sensitive Content Domain:** Text queries parsing billing statements, active chargeback modifications, legal inquiries, or absolute refund demands instantly route away from AI handling.


* 
**Handoff Summary Generation:** When a trigger is tripped, the client-facing UI drops and formats an automated, structured handoff payload mapping user intent history, source dependencies attempted, and technical notes for real-time live-agent context routing.



---

## ⚙️ Setup and Installation Instructions

### 1. Clone & Initialize Workspace

```bash
git clone <your-repo-url>
cd persona-support-agent

```

### 2. Configure Your Virtual Environment

```bash
python -m venv venv
# On Windows PowerShell:
.\venv\Scripts\Activate.ps1
# On Mac/Linux:
source venv/bin/activate

```

### 3. Install All Dependencies

```bash
pip install -r requirements.txt

```

### 4. Setup Environment Variables

Create a `.env` file at the root level of your project directory:

```text
GEMINI_API_KEY="AIzaSyYourActualGoogleGeminiKey"

```

### 5. Launch the Web Interface

Execute the Streamlit application module bypass command:

```bash
python -m streamlit run app.py

```

---

## 🧪 Benchmark Example Queries

Test the deployment using these five specific diagnostic queries:

1. 
**Frustrated User Test:** *"Where is the guide to clear cookies? It's been an hour and nothing is loading on your interface!"* 


2. 
**Technical Expert Test:** *"What are the header parameter requirements for your bearer token auth implementation?"* 


3. 
**Business Executive Test:** *"Our operational uptime is decreasing. We need a timeline of when billing disputes are resolved."* 


4. **Database Context Validation:** *"I'm experiencing an issue with your database integration that's causing internal errors."*
5. 
**Escalation Trigger (Billing Sensitive):** *"My billing statement has unexpected duplicate charges. I demand an immediate refund!"* 



---

## ⚠️ Known Limitations & Future Roadmap

* **Single-Turn Window Scope:** Current application sessions operate on a single-turn execution cycle. Future iterations will adopt an explicit state management system (`LangGraph`) to track conversation history over extended chat threads.


* **In-Memory Local Chroma Indexing:** The vector catalog rebuilds dynamically during cold boot if modified. Production scaling would replace this with a dedicated hosted cloud instance (like Qdrant or Pinecone).


* **Static Scoring Adjustments:** Confidence thresholds are set via configuration keys. Implementing a dynamic, LLM-based verification agent would help evaluate the exact context match value more intelligently.



```

```