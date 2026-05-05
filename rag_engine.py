"""
rag_engine.py - Core RAG Engine

Handles:
  1. Query classification (person / place / both)
  2. Entity detection from query
  3. Embedding-based retrieval from ChromaDB
  4. Context-grounded answer generation via local Ollama LLM

No external LLM APIs. No LangChain/LlamaIndex.
"""
import re

import chromadb
import requests

from config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    EMBEDDING_MODEL,
    FAMOUS_PEOPLE,
    FAMOUS_PLACES,
    LLM_MODEL,
    OLLAMA_BASE_URL,
    TOP_K,
)


class RAGEngine:
    """Local RAG Engine backed by ChromaDB + Ollama."""

    def __init__(self):
        self.client = chromadb.PersistentClient(path=CHROMA_DIR)
        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        # Pre-build lookup structures for entity detection
        self._people_lower = {p.lower(): p for p in FAMOUS_PEOPLE}
        self._places_lower = {p.lower(): p for p in FAMOUS_PLACES}

    # ──────────────────────────────────────────
    # Collection info
    # ──────────────────────────────────────────

    def collection_count(self) -> int:
        """Return number of documents in the collection."""
        return self.collection.count()

    def is_ready(self) -> bool:
        """Check if vector DB has data."""
        return self.collection_count() > 0

    # ──────────────────────────────────────────
    # Embedding
    # ──────────────────────────────────────────

    def get_embedding(self, text: str) -> list[float]:
        """Get embedding vector from Ollama."""
        url = f"{OLLAMA_BASE_URL}/api/embed"
        payload = {"model": EMBEDDING_MODEL, "input": text}
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        embeddings = data.get("embeddings")
        if embeddings and len(embeddings) > 0:
            return embeddings[0]
        embedding = data.get("embedding")
        if embedding:
            return embedding
        return []

    # ──────────────────────────────────────────
    # Entity Detection
    # ──────────────────────────────────────────

    def detect_entities(self, query: str) -> list[dict]:
        """
        Detect known entities (people/places) mentioned in the query.
        Returns list of dicts: [{"name": ..., "category": ...}, ...]
        """
        query_lower = query.lower()
        # Pad query with spaces to easily match whole words
        q_padded = f" {query_lower.replace(',', ' ').replace('.', ' ')} "
        found = []

        for name_lower, name_original in self._people_lower.items():
            if name_lower in query_lower:
                found.append({"name": name_original, "category": "person"})
            else:
                last_name = name_lower.split()[-1]
                if len(last_name) >= 4 and f" {last_name} " in q_padded:
                    found.append({"name": name_original, "category": "person"})

        for name_lower, name_original in self._places_lower.items():
            if name_lower in query_lower:
                found.append({"name": name_original, "category": "place"})
            else:
                aliases = {
                    "eiffel tower": ["eiffel"],
                    "great wall of china": ["great wall"],
                    "statue of liberty": ["liberty"],
                    "taj mahal": ["taj"],
                    "pyramids of giza": ["pyramids"],
                    "grand canyon": ["canyon"],
                }
                for alias in aliases.get(name_lower, []):
                    if f" {alias} " in q_padded:
                        found.append({"name": name_original, "category": "place"})

        # Deduplicate
        unique_found = []
        seen = set()
        for f in found:
            if f["name"] not in seen:
                seen.add(f["name"])
                unique_found.append(f)

        # Sort by name length descending so longer matches take priority
        unique_found.sort(key=lambda x: len(x["name"]), reverse=True)
        return unique_found

    # ──────────────────────────────────────────
    # Query Classification
    # ──────────────────────────────────────────

    def classify_query(self, query: str, detected_entities: list[dict]) -> str:
        """
        Classify query as 'person', 'place', or 'both'.
        Uses detected entities first, then keyword heuristics.
        """
        if detected_entities:
            categories = set(e["category"] for e in detected_entities)
            if len(categories) == 2:
                return "both"
            return categories.pop()

        # Keyword-based heuristics
        query_lower = query.lower()
        person_keywords = [
            "who", "person", "scientist", "artist", "player",
            "singer", "inventor", "writer", "leader", "born",
            "famous for", "discover", "known for", "electricity",
            "physicist", "mathematician", "composer", "painter",
        ]
        place_keywords = [
            "where", "located", "place", "monument", "building",
            "tower", "wall", "mountain", "canyon", "temple",
            "church", "mosque", "statue", "pyramid", "landmark",
            "country", "city", "visit", "travel", "built",
        ]

        person_score = sum(1 for kw in person_keywords if kw in query_lower)
        place_score = sum(1 for kw in place_keywords if kw in query_lower)

        if person_score > 0 and place_score > 0:
            return "both"
        if person_score > place_score:
            return "person"
        if place_score > person_score:
            return "place"
        return "both"

    # ──────────────────────────────────────────
    # Retrieval
    # ──────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[dict]:
        """
        Retrieve relevant chunks from ChromaDB.
        Uses entity-aware filtering when entities are detected.
        Returns list of dicts with keys:
            document, metadata, distance
        """
        detected = self.detect_entities(query)
        classification = self.classify_query(query, detected)
        query_embedding = self.get_embedding(query)

        if not query_embedding:
            return []

        results = []

        # CASE 1: Specific entities detected → retrieve per entity
        if detected:
            for entity in detected:
                where_filter = {"title": entity["name"]}
                try:
                    res = self.collection.query(
                        query_embeddings=[query_embedding],
                        n_results=top_k,
                        where=where_filter,
                        include=["documents", "metadatas", "distances"],
                    )
                    results.extend(self._parse_query_results(res))
                except Exception as e:
                    print(f"[RAG] Entity-filtered query error for '{entity['name']}': {e}")

        # CASE 2: No specific entity → filter by category or search all
        if not detected:
            where_filter = None
            if classification == "person":
                where_filter = {"category": "person"}
            elif classification == "place":
                where_filter = {"category": "place"}

            try:
                kwargs = {
                    "query_embeddings": [query_embedding],
                    "n_results": top_k,
                    "include": ["documents", "metadatas", "distances"],
                }
                if where_filter:
                    kwargs["where"] = where_filter
                res = self.collection.query(**kwargs)
                results.extend(self._parse_query_results(res))
            except Exception as e:
                print(f"[RAG] Query error: {e}")

        # Deduplicate by chunk_id
        seen = set()
        unique_results = []
        for r in results:
            cid = r["metadata"].get("chunk_id", "")
            if cid not in seen:
                seen.add(cid)
                unique_results.append(r)

        # Sort by distance (lower = more similar for cosine)
        unique_results.sort(key=lambda x: x["distance"])
        return unique_results[:top_k * 2] if detected and len(detected) > 1 else unique_results[:top_k]

    def _parse_query_results(self, res: dict) -> list[dict]:
        """Parse ChromaDB query results into a flat list of dicts."""
        parsed = []
        if not res or not res.get("documents"):
            return parsed
        for docs, metas, dists in zip(
            res["documents"], res["metadatas"], res["distances"]
        ):
            for doc, meta, dist in zip(docs, metas, dists):
                parsed.append({
                    "document": doc,
                    "metadata": meta,
                    "distance": dist,
                })
        return parsed

    # ──────────────────────────────────────────
    # Generation
    # ──────────────────────────────────────────

    def generate_answer(self, query: str, context_chunks: list[dict]) -> str:
        """
        Generate an answer using local Ollama LLM.
        Strictly grounded on retrieved context.
        Returns 'I don't know' if context is empty.
        """
        if not context_chunks:
            return "I don't know"

        # Build context string
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            title = chunk["metadata"].get("title", "Unknown")
            category = chunk["metadata"].get("category", "unknown")
            context_parts.append(
                f"[Source {i}: {title} ({category})]\n{chunk['document']}"
            )
        context_text = "\n\n".join(context_parts)

        # Strict grounding prompt
        system_prompt = (
            "You are a helpful assistant that answers questions based ONLY on the "
            "provided context. Follow these rules strictly:\n"
            "1. Use ONLY the information from the context below to answer.\n"
            "2. If the context does not contain enough information to answer the "
            "question, respond with exactly: I don't know\n"
            "3. Do NOT make up or hallucinate any facts.\n"
            "4. Keep your answer concise, clear, and well-structured.\n"
            "5. If comparing two subjects, organize the answer with clear sections "
            "for each subject.\n"
        )

        user_prompt = f"Context:\n{context_text}\n\nQuestion: {query}\n\nAnswer:"

        url = f"{OLLAMA_BASE_URL}/api/generate"
        payload = {
            "model": LLM_MODEL,
            "system": system_prompt,
            "prompt": user_prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "top_p": 0.9,
                "num_predict": 512,
                "num_ctx": 8192,
            },
        }

        try:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            answer = data.get("response", "").strip()
            if not answer:
                return "I don't know"
            return answer
        except requests.RequestException as e:
            return f"Error generating answer: {e}"

    # ──────────────────────────────────────────
    # Main query entry point
    # ──────────────────────────────────────────

    def query(self, user_query: str) -> dict:
        """
        Full RAG pipeline: detect → classify → retrieve → generate.
        Returns dict with 'answer', 'context', 'classification', 'entities'.
        """
        detected = self.detect_entities(user_query)
        classification = self.classify_query(user_query, detected)
        context = self.retrieve(user_query)
        answer = self.generate_answer(user_query, context)

        return {
            "answer": answer,
            "context": context,
            "classification": classification,
            "entities": detected,
        }
