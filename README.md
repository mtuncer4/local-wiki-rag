# 📚 Local Wikipedia RAG Assistant

A **fully local** Retrieval-Augmented Generation (RAG) system that answers questions about famous people and places using Wikipedia data, local embeddings, and a local LLM. No external APIs, no cloud services — everything runs on your machine.

**Demo Video:** `https://drive.google.com/file/d/1jyyEiUL5Nr5vPvq-bIPvyOvAEFl91Adi/view?usp=sharing`

---

## 🏗️ Architecture Overview

```
Wikipedia API ──► ingest.py ──► ChromaDB (local vector store)
                                      │
User Query ──► rag_engine.py ──► Query Embedding ──► ChromaDB Retrieval
                    │                                       │
                    └── Ollama LLM (llama3.2:3b) ◄─── Context Chunks
                                │
                          Grounded Answer ──► Streamlit Chat UI
```

| Component       | Technology           | Role                                  |
|-----------------|----------------------|---------------------------------------|
| Embedding       | `nomic-embed-text`   | Local vector embeddings via Ollama    |
| LLM             | `llama3.2:3b`        | Local answer generation via Ollama    |
| Vector Store    | ChromaDB             | Persistent local vector database      |
| UI              | Streamlit            | Chat interface with context viewer    |
| Data Source     | Wikipedia API        | Used only during ingestion            |

### Design Choice: Single Vector Store with Metadata

We chose **Option B** (one vector store with metadata filtering) over Option A (two separate stores). This approach uses a single ChromaDB collection where each chunk has a `category` metadata field (`person` or `place`). This simplifies codebase maintenance, allows cross-category queries, and enables comparison queries across people and places without managing multiple stores.

---

## 📁 Project Structure

```
ainww/
├── config.py            # Configuration: entities, models, paths, settings
├── ingest.py            # Data ingestion pipeline (fetch → chunk → embed → store)
├── rag_engine.py        # Core RAG engine (detect → classify → retrieve → generate)
├── app.py               # Streamlit chat UI
├── test_queries.py      # Automated test suite with required queries
├── verify_setup.py      # Environment verification script
├── requirements.txt     # Python dependencies
├── .gitignore           # Excludes .venv, data/, chroma_db/, __pycache__/
├── README.md            # This file
├── Product_prd.md       # Product Requirements Document
└── recommendation.md    # Production recommendations & improvements
```

**Runtime directories** (generated, NOT in git):
```
├── .venv/               # Python virtual environment
├── data/                # Downloaded Wikipedia articles
│   └── raw/
│       ├── people/      # JSON files for each person
│       └── places/      # JSON files for each place
└── chroma_db/           # ChromaDB persistent vector store
```

---

## ⚙️ Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| **Python**  | 3.11+   | Tested with 3.11 and 3.13 |
| **Ollama**  | Latest  | Download from [ollama.com](https://ollama.com) |
| **Git**     | Latest  | For version control |

---

## 🚀 Setup & Installation

### For macOS / Linux

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/ainww.git
cd ainww

# 2. Create virtual environment
python3 -m venv .venv

# 3. Activate virtual environment
source .venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Download Ollama models (make sure Ollama app is running)
ollama pull nomic-embed-text
ollama pull llama3.2:3b

# 6. Run data ingestion (fetches Wikipedia articles and builds vector DB)
python ingest.py --reset

# 7. Launch the Streamlit chat UI
streamlit run app.py
```

### For Windows (PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/<your-username>/ainww.git
cd ainww

# 2. Create virtual environment
py -3.11 -m venv .venv

# 3. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 4. Install dependencies
pip install -r requirements.txt

# 5. Download Ollama models (make sure Ollama app is running)
ollama pull nomic-embed-text
ollama pull llama3.2:3b

# 6. Run data ingestion
python ingest.py --reset

# 7. Launch the Streamlit chat UI
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## 🔍 Features

### Ingestion Pipeline (`ingest.py`)
- Fetches 20 famous people + 20 famous places from Wikipedia
- Word-based chunking (200 words, 50 overlap)
- Local embedding via Ollama `nomic-embed-text`
- Persistent storage in ChromaDB
- `--reset` flag to start fresh
- `--limit N` flag for quick testing
- Verbose progress output

### RAG Engine (`rag_engine.py`)
- **Entity Detection**: Identifies known people/places in queries
- **Query Classification**: person / place / both (rule-based)
- **Smart Retrieval**: Entity-filtered when entities detected, category-filtered otherwise
- **Compare Support**: Retrieves context for both entities in comparison queries
- **Grounded Generation**: Strict LLM prompt prevents hallucination
- **Failure Handling**: Returns "I don't know" when context is insufficient

### Chat UI (`app.py`)
- Streamlit-based chat interface with modern dark theme
- Persistent chat history
- "View Retrieved Context" expander showing:
  - Title, category, source URL, chunk ID, similarity score, chunk text
- "Clear Chat History" button
- Example questions in sidebar
- DB readiness check with error message

---

## 📝 Example Queries

### Person Queries
- "Who was Albert Einstein and what is he known for?"
- "What did Marie Curie discover?"
- "Why is Nikola Tesla famous?"
- "What is Frida Kahlo known for?"

### Place Queries
- "Where is the Eiffel Tower located?"
- "Why is the Great Wall of China important?"
- "What is Machu Picchu?"
- "What was the Colosseum used for?"
- "Where is Mount Everest?"

### Compare Queries
- "Compare Lionel Messi and Cristiano Ronaldo"
- "Compare Albert Einstein and Nikola Tesla"
- "Compare the Eiffel Tower and the Statue of Liberty"

### Cross-Category Queries
- "Which famous place is located in Turkey?"
- "Which person is associated with electricity?"

### Failure Cases (should return "I don't know")
- "Who is the president of Mars?"
- "Tell me about a random unknown person John Doe"

---

## 🧪 Running Tests

Run the automated test suite to verify all queries work correctly:

```bash
# macOS / Linux
python test_queries.py

# Windows
python test_queries.py
```

The test suite covers 53 queries across all categories: person, place, compare, cross-category, and failure cases.

---

## 📊 Technical Details

### Chunking Strategy
- **Method**: Word-based splitting
- **Chunk size**: 200 words
- **Overlap**: 50 words
- **Rationale**: Preserves context at boundaries; word-based is more predictable than character-based for natural language

### Retrieval Strategy
- **Entity-aware**: If query mentions a known entity, retrieves only that entity's chunks
- **Category-aware**: If no entity detected, filters by person/place category
- **Compare queries**: Retrieves chunks for both entities separately
- **Top-K**: 20 chunks per query
- **Distance metric**: Cosine similarity

### Generation Strategy
- **Model**: `llama3.2:3b` (local, via Ollama)
- **Temperature**: 0.3 (low for factual accuracy)
- **Grounding**: Strict system prompt enforces context-only answers
- **Fallback**: "I don't know" when context is empty or insufficient

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError` | Make sure your virtual environment is activated |
| `Ollama connection refused` | Start Ollama app or run `ollama serve` in a separate terminal |
| `429 Too Many Requests` (during ingestion) | Wikipedia rate limit. Wait 1–2 minutes and run `python ingest.py` again (it resumes) |
| Streamlit won't start | Use `streamlit run app.py`, not `python app.py` |
| Empty answers / "I don't know" for valid queries | Run `python ingest.py --reset` to rebuild the vector DB |
| Slow responses | Normal for local LLM. Depends on hardware (CPU vs GPU) |

---

## 📄 License

This project is for educational purposes (university coursework).
