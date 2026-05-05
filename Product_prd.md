# Product Requirements Document (PRD)
## Local Wikipedia RAG Assistant

---

## 1. Product Goal

Build a **fully local** Retrieval-Augmented Generation (RAG) assistant that answers user questions about famous people and places using Wikipedia as the knowledge source. The system must operate entirely on localhost without any external LLM API calls, cloud services, or internet access at query time.

---

## 2. Target Users

- **Primary**: University students and educators exploring RAG systems
- **Secondary**: Developers learning to build local AI applications
- **Evaluator**: Course instructor assessing the project for grading

---

## 3. User Stories

| ID | As a... | I want to... | So that... |
|----|---------|-------------|-----------|
| US-1 | User | Ask questions about famous people | I can get factual, sourced answers |
| US-2 | User | Ask questions about famous places | I can learn about landmarks and locations |
| US-3 | User | Compare two entities | I can understand their differences and similarities |
| US-4 | User | See the retrieved context | I can verify the answer's source |
| US-5 | User | Get "I don't know" for unknown topics | I am not misled by hallucinated answers |
| US-6 | Developer | Run the system entirely locally | I don't need API keys or cloud services |
| US-7 | Evaluator | Follow the README to set up and test | I can grade the project without issues |

---

## 4. Functional Requirements

### 4.1 Data Ingestion
- **FR-1**: Fetch Wikipedia articles for 20 famous people and 20 famous places via the MediaWiki API
- **FR-2**: Store raw article data locally in `data/raw/people/` and `data/raw/places/`
- **FR-3**: Chunk articles using word-based splitting (200 words, 50 overlap)
- **FR-4**: Generate embeddings locally using Ollama `nomic-embed-text`
- **FR-5**: Store chunks with metadata in ChromaDB persistent collection
- **FR-6**: Support `--reset` flag to clear and rebuild data
- **FR-7**: Support `--limit N` flag for quick testing with fewer entities
- **FR-8**: Display verbose progress during ingestion

### 4.2 Query Processing
- **FR-9**: Detect known entities (people/places) mentioned in user queries
- **FR-10**: Classify queries as person, place, or both
- **FR-11**: Apply entity-specific metadata filtering during retrieval
- **FR-12**: Support comparison queries with multi-entity retrieval
- **FR-13**: Return top-K relevant chunks ranked by cosine similarity

### 4.3 Answer Generation
- **FR-14**: Generate answers using local Ollama LLM (`llama3.2:3b`)
- **FR-15**: Ground all answers strictly in retrieved context
- **FR-16**: Return "I don't know" when context is insufficient
- **FR-17**: Prevent hallucination through strict system prompts

### 4.4 User Interface
- **FR-18**: Provide Streamlit-based chat interface
- **FR-19**: Display chat history with message persistence
- **FR-20**: Show retrieved context in expandable sections (title, category, URL, chunk ID, similarity score)
- **FR-21**: Provide "Clear Chat History" button
- **FR-22**: Warn users when vector database is empty

---

## 5. Non-Functional Requirements

| ID | Requirement | Target |
|----|------------|--------|
| NFR-1 | Query response time | < 30 seconds (depends on hardware) |
| NFR-2 | Ingestion time (full) | < 30 minutes for 40 entities |
| NFR-3 | Python compatibility | Python 3.11.x |
| NFR-4 | Platform | Windows 10/11 with VS Code |
| NFR-5 | Storage | < 500 MB for data + vector store |
| NFR-6 | Memory | < 4 GB RAM during operation |

---

## 6. Local-Only Constraints

| Constraint | Description |
|-----------|-------------|
| **No External LLM API** | No OpenAI, Anthropic, Google, or any cloud LLM service |
| **No Heavy Frameworks** | No LangChain, LlamaIndex, or similar frameworks that abstract core RAG logic |
| **Localhost Only** | All services run on `localhost` (Ollama, ChromaDB, Streamlit) |
| **Offline at Query Time** | After ingestion, the system must work without internet |
| **Wikipedia Only During Ingestion** | Wikipedia API is used only during the `ingest.py` phase |

---

## 7. Success Criteria

- [ ] All 40 entities (20 people + 20 places) successfully ingested
- [ ] Person queries return relevant, grounded answers
- [ ] Place queries return relevant, grounded answers
- [ ] Compare queries retrieve context for both entities
- [ ] Cross-category queries are classified and answered correctly
- [ ] Failure cases return "I don't know" (no hallucination)
- [ ] Retrieved context is visible in the UI with full metadata
- [ ] System runs entirely on localhost without external API calls
- [ ] Setup can be replicated by following the README alone

---

## 8. Scope

### In Scope
- Wikipedia data for 20 people + 20 places
- Local RAG pipeline (embed → store → retrieve → generate)
- Streamlit chat UI with context transparency
- Automated test suite
- Comprehensive documentation (README, PRD, recommendations)

### Out of Scope
- Multi-user support
- Authentication / authorization
- Production deployment (Docker, cloud hosting)
- Real-time Wikipedia updates
- Multi-language support
- Image or multimedia retrieval
- Fine-tuning of models
