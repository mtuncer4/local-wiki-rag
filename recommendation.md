# Recommendations for Production Deployment
## Local Wikipedia RAG Assistant

This document outlines recommendations for improving and scaling the Local Wikipedia RAG Assistant for production use.

---

## 1. Scalability

### Current Limitations
- Single-threaded ingestion processes entities sequentially
- ChromaDB stores all data on a single machine
- Ollama runs one model instance at a time

### Recommendations
- **Horizontal Scaling**: Deploy ChromaDB in server mode behind a load balancer for multi-user access
- **Batch Processing**: Process multiple entities concurrently using Python `asyncio` or `multiprocessing`
- **Sharding**: Partition the vector store by category (people, places, events) for faster retrieval
- **Connection Pooling**: Use connection pools for Ollama API to handle concurrent requests

---

## 2. Caching

### Current State
- No caching; every query generates a new embedding and LLM call

### Recommendations
- **Query Cache**: Cache embedding vectors for repeated or similar queries using an LRU cache
- **Response Cache**: Cache full responses for exact query matches with a TTL (e.g., 1 hour)
- **Embedding Cache**: Cache computed embeddings during ingestion to speed up re-ingestion
- **Implementation**: Use Python's `functools.lru_cache` or Redis for distributed caching

---

## 3. Async Ingestion

### Current State
- Synchronous, blocking ingestion with `requests.get`

### Recommendations
- **Async HTTP**: Use `aiohttp` + `asyncio` for non-blocking Wikipedia API calls
- **Batch Embeddings**: Send multiple texts to the embedding model in a single API call (Ollama supports this)
- **Background Workers**: Use Celery or Python `multiprocessing` for background ingestion jobs
- **Progress Tracking**: Implement a progress database to resume interrupted ingestion

---

## 4. Batch Embeddings

### Current State
- One embedding request per chunk (sequential)

### Recommendations
- **Batch API**: Ollama's `/api/embed` endpoint supports batch input — send multiple chunks at once
- **Optimal Batch Size**: Experiment with batch sizes of 10–50 chunks depending on GPU memory
- **Expected Speedup**: 3–5x faster ingestion with batched embeddings

---

## 5. Better Reranking

### Current State
- Pure cosine similarity ranking from ChromaDB

### Recommendations
- **Cross-Encoder Reranking**: After initial retrieval, use a cross-encoder model to rerank top-K results
- **BM25 Hybrid Search**: Combine dense vector search with sparse BM25 keyword search for better recall
- **Reciprocal Rank Fusion (RRF)**: Merge rankings from multiple retrieval methods
- **Contextual Compression**: Use an LLM to extract only the most relevant sentences from each chunk
- **Metadata Boosting**: Boost scores for chunks matching detected entities

---

## 6. Monitoring & Observability

### Current State
- Print statements for debugging; no structured logging

### Recommendations
- **Structured Logging**: Use Python `logging` module with JSON format for machine-readable logs
- **Metrics Collection**: Track query latency, retrieval scores, LLM response times, and cache hit rates
- **Dashboards**: Use Grafana + Prometheus for real-time monitoring
- **Error Tracking**: Implement Sentry or similar for error alerting
- **Query Analytics**: Log and analyze query patterns to improve retrieval quality

---

## 7. Latency Optimization

### Current State
- End-to-end query latency: 5–30 seconds (hardware dependent)

### Recommendations
- **GPU Acceleration**: Ensure Ollama uses GPU (CUDA/ROCm) for both embedding and generation
- **Smaller Models**: Use quantized models (Q4_K_M) for faster inference
- **Streaming Responses**: Use Ollama's streaming API to show partial answers as they generate
- **Precomputed Embeddings**: Cache frequently queried terms
- **Reduced top_k**: Use top_k=3 for simple queries, top_k=5 for complex ones
- **Connection Keep-Alive**: Use persistent HTTP connections to Ollama

---

## 8. Model Selection

### Current State
- Embedding: `nomic-embed-text` (768-dim)
- LLM: `llama3.2:3b` (3B parameters)

### Recommendations for Different Use Cases

| Use Case | Embedding Model | LLM Model | Notes |
|----------|----------------|-----------|-------|
| Low-resource | `nomic-embed-text` | `llama3.2:1b` | Minimal GPU required |
| Balanced | `nomic-embed-text` | `llama3.2:3b` | Current setup, good tradeoff |
| High quality | `mxbai-embed-large` | `llama3.1:8b` | Better answers, needs more GPU |
| Best quality | `mxbai-embed-large` | `llama3.1:70b` | Enterprise-grade, needs 48GB+ VRAM |

### Model Selection Criteria
- **Accuracy vs. Speed**: Larger models produce better answers but have higher latency
- **VRAM Requirements**: 3B models need ~3GB, 8B models need ~5GB, 70B models need ~40GB
- **Context Window**: Ensure the model's context window fits the retrieved context

---

## 9. GPU Usage

### Recommendations
- **Verify GPU Detection**: Run `ollama ps` to check if GPU is being used
- **CUDA Toolkit**: Install matching CUDA toolkit for your GPU driver
- **VRAM Management**: Monitor VRAM usage with `nvidia-smi`
- **Model Offloading**: Use `num_gpu` parameter to control GPU layer offloading
- **Batch Inference**: GPU utilization improves significantly with batched requests

---

## 10. Security

### Current State
- Runs on localhost only; no authentication

### Recommendations for Production
- **Input Sanitization**: Validate and sanitize user queries to prevent prompt injection
- **Rate Limiting**: Implement request rate limiting to prevent abuse
- **Authentication**: Add user authentication (e.g., OAuth2, API keys)
- **HTTPS**: Use TLS/SSL for all API communication
- **Data Privacy**: Ensure no PII is stored in the vector database
- **Audit Logging**: Log all queries and responses for compliance
- **Network Isolation**: Keep Ollama and ChromaDB on internal network only

---

## 11. Data Refresh Strategy

### Current State
- One-time ingestion; no update mechanism

### Recommendations
- **Scheduled Re-ingestion**: Cron job to refresh Wikipedia data weekly/monthly
- **Incremental Updates**: Track article revision IDs to fetch only changed articles
- **Version Control**: Tag ChromaDB collections with ingestion timestamps
- **Stale Data Detection**: Alert when data is older than a configured threshold
- **Multi-Source Support**: Extend ingestion to support multiple data sources (e.g., news, academic papers)

---

## 12. Tradeoffs & Future Improvements

### Current Tradeoffs

| Tradeoff | Current Choice | Alternative | Rationale |
|----------|---------------|-------------|-----------|
| Chunk size | 200 words | 100–500 words | Balances context and precision |
| Overlap | 50 words | 0–100 words | Prevents information loss at boundaries |
| Top-K | 5 | 3–10 | More chunks = more context but slower |
| Temperature | 0.3 | 0.0–0.7 | Low temp for factual accuracy |
| Model size | 3B params | 1B–70B | Balances quality and speed |

### Future Improvements
1. **Multi-modal Support**: Add image retrieval from Wikipedia articles
2. **Conversation Memory**: Track conversation context for follow-up questions
3. **Entity Linking**: Use Wikipedia's internal links for related entity discovery
4. **Feedback Loop**: Allow users to rate answers and improve retrieval quality
5. **A/B Testing**: Compare different chunking strategies, models, and prompts
6. **Multi-language**: Support Wikipedia articles in multiple languages
7. **Docker Deployment**: Containerize the entire stack for easy deployment
8. **API Endpoint**: Add a REST API alongside the Streamlit UI
9. **Document Upload**: Allow users to add their own documents to the knowledge base
10. **Advanced Summarization**: Generate summaries of entity articles on demand
