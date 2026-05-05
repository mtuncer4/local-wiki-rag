"""
ingest.py - Wikipedia Data Ingestion Pipeline

Fetches Wikipedia articles for famous people and places,
chunks them, generates local embeddings via Ollama,
and stores everything in a ChromaDB persistent vector store.

Usage:
    python ingest.py              # Full ingestion (resume-safe)
    python ingest.py --reset      # Wipe data/ and chroma_db/, start fresh
    python ingest.py --limit 2    # Process only first N entities per category
    python ingest.py --reset --limit 2  # Combined
"""
import argparse
import json
import os
import shutil
import sys
import io
import time

# Fix Unicode output on Windows (Turkish cp1254 can't print emoji)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import chromadb
import requests
from tqdm import tqdm

from config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    EMBEDDING_MODEL,
    FAMOUS_PEOPLE,
    FAMOUS_PLACES,
    OLLAMA_BASE_URL,
    RAW_PEOPLE_DIR,
    RAW_PLACES_DIR,
    WIKIPEDIA_API_URL,
    WIKIPEDIA_REQUEST_TIMEOUT,
    WIKIPEDIA_USER_AGENT,
)


# ──────────────────────────────────────────────
# Wikipedia Fetching
# ──────────────────────────────────────────────

def fetch_wikipedia_article(title: str) -> dict | None:
    """
    Fetch the plain-text extract of a Wikipedia article using the
    MediaWiki API.  Returns dict with 'title', 'text', 'url' or None.
    """
    params = {
        "action": "query",
        "titles": title,
        "prop": "extracts",
        "explaintext": True,
        "redirects": 1,
        "format": "json",
    }
    headers = {"User-Agent": WIKIPEDIA_USER_AGENT}

    try:
        resp = requests.get(
            WIKIPEDIA_API_URL,
            params=params,
            headers=headers,
            timeout=WIKIPEDIA_REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        pages = data.get("query", {}).get("pages", {})

        for page_id, page_data in pages.items():
            if page_id == "-1":
                print(f"  [WARNING] Wikipedia page not found: {title}")
                return None
            text = page_data.get("extract", "")
            resolved_title = page_data.get("title", title)
            url = f"https://en.wikipedia.org/wiki/{resolved_title.replace(' ', '_')}"
            return {"title": resolved_title, "text": text, "url": url}
    except requests.RequestException as e:
        print(f"  [ERROR] Failed to fetch '{title}': {e}")
        return None
    return None


def save_raw_article(article: dict, category: str) -> str:
    """Save raw article JSON to data/raw/{category}/."""
    if category == "person":
        out_dir = RAW_PEOPLE_DIR
    else:
        out_dir = RAW_PLACES_DIR

    os.makedirs(out_dir, exist_ok=True)
    safe_name = article["title"].replace(" ", "_").replace("/", "_")
    path = os.path.join(out_dir, f"{safe_name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(article, f, ensure_ascii=False, indent=2)
    return path


# ──────────────────────────────────────────────
# Chunking (word-based)
# ──────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into chunks of approximately `chunk_size` words with
    `overlap` words of overlap between consecutive chunks.
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end >= len(words):
            break
        start += chunk_size - overlap
    return chunks


# ──────────────────────────────────────────────
# Ollama Embedding
# ──────────────────────────────────────────────

def get_embedding(text: str) -> list[float]:
    """Get embedding vector from Ollama local API."""
    url = f"{OLLAMA_BASE_URL}/api/embed"
    payload = {"model": EMBEDDING_MODEL, "input": text}
    try:
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        embeddings = data.get("embeddings")
        if embeddings and len(embeddings) > 0:
            return embeddings[0]
        # Fallback for older Ollama versions
        embedding = data.get("embedding")
        if embedding:
            return embedding
        print(f"  [ERROR] No embedding returned. Response keys: {list(data.keys())}")
        return []
    except requests.RequestException as e:
        print(f"  [ERROR] Embedding request failed: {e}")
        return []


# ──────────────────────────────────────────────
# Process a single entity
# ──────────────────────────────────────────────

def process_entity(title: str, category: str, collection) -> int:
    """
    Fetch, chunk, embed, and store one entity.
    Returns the number of chunks added.
    """
    print(f"\nProcessing: {title} ({category})")
    print(f"  Step 1/4: Fetching Wikipedia article...")

    article = fetch_wikipedia_article(title)
    if not article or not article.get("text"):
        print(f"  [SKIP] No content retrieved for '{title}'")
        return 0

    # Save raw
    raw_path = save_raw_article(article, category)
    print(f"  Step 2/4: Saved raw article -> {raw_path}")

    # Chunk
    chunks = chunk_text(article["text"])
    print(f"  Step 3/4: Created {len(chunks)} chunks (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    if not chunks:
        print(f"  [SKIP] No chunks generated for '{title}'")
        return 0

    # Embed and store
    print(f"  Step 4/4: Generating embeddings and storing in ChromaDB...")
    added = 0
    for idx, chunk in enumerate(tqdm(chunks, desc=f"  Embedding {title}", leave=False)):
        embedding = get_embedding(chunk)
        if not embedding:
            print(f"    [WARNING] Empty embedding for chunk {idx}, skipping")
            continue

        chunk_id = f"{title.replace(' ', '_')}_{category}_chunk_{idx}"
        metadata = {
            "title": article["title"],
            "category": category,
            "source_url": article["url"],
            "chunk_id": chunk_id,
            "chunk_index": idx,
        }

        collection.add(
            ids=[chunk_id],
            documents=[chunk],
            embeddings=[embedding],
            metadatas=[metadata],
        )
        added += 1

    print(f"  ✓ Added {added}/{len(chunks)} chunks for '{title}'")
    return added


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Ingest Wikipedia data into ChromaDB")
    parser.add_argument("--reset", action="store_true", help="Delete existing data/ and chroma_db/ before ingesting")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N entities per category (for quick testing)")
    args = parser.parse_args()

    print("=" * 60)
    print("  Local Wikipedia RAG - Data Ingestion Pipeline")
    print("=" * 60)

    # ── Init ChromaDB first (needed for reset via API) ──
    print(f"Initializing ChromaDB at: {CHROMA_DIR}")
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # ── Reset ──
    if args.reset:
        print("\n[RESET] Cleaning up old data...")
        # Delete raw data folder
        if os.path.exists(DATA_DIR):
            shutil.rmtree(DATA_DIR, ignore_errors=True)
            print(f"  Deleted: {DATA_DIR}")
        # Delete ChromaDB collection via API (avoids Windows file lock issues)
        try:
            client.delete_collection(name=CHROMA_COLLECTION_NAME)
            print(f"  Deleted ChromaDB collection: '{CHROMA_COLLECTION_NAME}'")
        except Exception:
            print(f"  Collection '{CHROMA_COLLECTION_NAME}' did not exist, skipping.")
        print("[RESET] Done.\n")

    # ── Ensure directories exist ──
    os.makedirs(RAW_PEOPLE_DIR, exist_ok=True)
    os.makedirs(RAW_PLACES_DIR, exist_ok=True)

    # ── Get or create collection ──
    collection = client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    existing_count = collection.count()
    print(f"Collection '{CHROMA_COLLECTION_NAME}' has {existing_count} existing documents.\n")

    # ── Build entity list ──
    people = FAMOUS_PEOPLE[:args.limit] if args.limit else FAMOUS_PEOPLE
    places = FAMOUS_PLACES[:args.limit] if args.limit else FAMOUS_PLACES

    print(f"Entities to process: {len(people)} people + {len(places)} places = {len(people) + len(places)} total")
    if args.limit:
        print(f"  (Limited to first {args.limit} per category)")
    print()

    total_chunks = 0
    start_time = time.time()

    # ── Process People ──
    print("─" * 40)
    print("  PEOPLE")
    print("─" * 40)
    for title in people:
        n = process_entity(title, "person", collection)
        total_chunks += n
        time.sleep(2)  # Wikipedia rate-limit koruması

    # ── Process Places ──
    print("\n" + "─" * 40)
    print("  PLACES")
    print("─" * 40)
    for title in places:
        n = process_entity(title, "place", collection)
        total_chunks += n
        time.sleep(2)  # Wikipedia rate-limit koruması

    elapsed = time.time() - start_time
    final_count = collection.count()

    print("\n" + "=" * 60)
    print("  INGESTION COMPLETE")
    print("=" * 60)
    print(f"  Total chunks added this run : {total_chunks}")
    print(f"  Total documents in collection: {final_count}")
    print(f"  Time elapsed                 : {elapsed:.1f} seconds")
    print(f"  ChromaDB path                : {CHROMA_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
