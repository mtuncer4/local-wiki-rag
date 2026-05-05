"""
verify_setup.py - Environment Verification Script

Checks that all prerequisites are met before running the RAG system:
  1. Python version (3.11 recommended)
  2. Required package imports
  3. Ollama API availability
  4. Embedding model test
  5. LLM model test
  6. ChromaDB collection status

Usage:
    .\.venv\Scripts\python.exe .\verify_setup.py
"""
import sys
import io

# Fix Unicode output on Windows (Turkish cp1254 can't print emoji)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')


def check_python_version():
    """Check Python version."""
    v = sys.version_info
    print(f"  Python version: {v.major}.{v.minor}.{v.micro}")
    if v.major == 3 and v.minor == 11:
        print("  ✅ Python 3.11 — Perfect!")
        return True
    elif v.major == 3 and v.minor in (10, 12):
        print(f"  ⚠️  Python 3.{v.minor} — Should work but 3.11 is recommended")
        return True
    elif v.major == 3 and v.minor >= 13:
        print(f"  ❌ Python 3.{v.minor} — May have compatibility issues! Use 3.11")
        return False
    else:
        print(f"  ❌ Python {v.major}.{v.minor} — Not supported! Use 3.11")
        return False


def check_imports():
    """Check that all required packages can be imported."""
    packages = {
        "streamlit": "streamlit",
        "requests": "requests",
        "chromadb": "chromadb",
        "tqdm": "tqdm",
    }
    all_ok = True
    for display_name, import_name in packages.items():
        try:
            mod = __import__(import_name)
            version = getattr(mod, "__version__", "unknown")
            print(f"  ✅ {display_name} ({version})")
        except ImportError:
            print(f"  ❌ {display_name} — NOT INSTALLED")
            all_ok = False
    return all_ok


def check_ollama_api():
    """Check if Ollama is running on localhost."""
    import requests
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=5)
        resp.raise_for_status()
        models = resp.json().get("models", [])
        model_names = [m.get("name", "") for m in models]
        print(f"  ✅ Ollama API is running")
        print(f"  Available models: {model_names}")
        return True, model_names
    except Exception as e:
        print(f"  ❌ Ollama API not reachable: {e}")
        print(f"     Make sure Ollama is running: ollama serve")
        return False, []


def check_embedding_model(model_names: list):
    """Test embedding generation."""
    import requests
    from config import EMBEDDING_MODEL

    if not any(EMBEDDING_MODEL in m for m in model_names):
        print(f"  ⚠️  Model '{EMBEDDING_MODEL}' not found in Ollama. Run: ollama pull {EMBEDDING_MODEL}")
        return False

    try:
        resp = requests.post(
            "http://localhost:11434/api/embed",
            json={"model": EMBEDDING_MODEL, "input": "test embedding"},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        embeddings = data.get("embeddings", data.get("embedding"))
        if embeddings:
            dim = len(embeddings[0]) if isinstance(embeddings[0], list) else len(embeddings)
            print(f"  ✅ Embedding model '{EMBEDDING_MODEL}' works (dim={dim})")
            return True
        else:
            print(f"  ❌ Embedding returned empty. Response: {list(data.keys())}")
            return False
    except Exception as e:
        print(f"  ❌ Embedding test failed: {e}")
        return False


def check_llm_model(model_names: list):
    """Test LLM generation."""
    import requests
    from config import LLM_MODEL

    if not any(LLM_MODEL in m for m in model_names):
        print(f"  ⚠️  Model '{LLM_MODEL}' not found in Ollama. Run: ollama pull {LLM_MODEL}")
        return False

    try:
        resp = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": "Say hello in one word.",
                "stream": False,
                "options": {"num_predict": 10},
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        response = data.get("response", "")
        print(f"  ✅ LLM model '{LLM_MODEL}' works — Response: '{response.strip()}'")
        return True
    except Exception as e:
        print(f"  ❌ LLM test failed: {e}")
        return False


def check_chromadb():
    """Check ChromaDB collection status."""
    import chromadb
    from config import CHROMA_COLLECTION_NAME, CHROMA_DIR
    import os

    if not os.path.exists(CHROMA_DIR):
        print(f"  ⚠️  ChromaDB directory not found at {CHROMA_DIR}")
        print(f"     Run: python ingest.py --reset")
        return False

    try:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        collection = client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)
        count = collection.count()
        print(f"  Collection: '{CHROMA_COLLECTION_NAME}'")
        print(f"  Document count: {count}")
        if count > 0:
            print(f"  ✅ ChromaDB has data!")
            return True
        else:
            print(f"  ⚠️  ChromaDB is empty. Run: python ingest.py --reset")
            return False
    except Exception as e:
        print(f"  ❌ ChromaDB error: {e}")
        return False


def main():
    print("=" * 60)
    print("  Local Wikipedia RAG - Setup Verification")
    print("=" * 60)

    checks = {}

    # 1. Python version
    print("\n[1/6] Python Version")
    checks["python"] = check_python_version()

    # 2. Package imports
    print("\n[2/6] Package Imports")
    checks["imports"] = check_imports()

    # 3. Ollama API
    print("\n[3/6] Ollama API")
    ollama_ok, model_names = check_ollama_api()
    checks["ollama"] = ollama_ok

    if ollama_ok:
        # 4. Embedding model
        print("\n[4/6] Embedding Model Test")
        checks["embedding"] = check_embedding_model(model_names)

        # 5. LLM model
        print("\n[5/6] LLM Model Test")
        checks["llm"] = check_llm_model(model_names)
    else:
        print("\n[4/6] Embedding Model Test — SKIPPED (Ollama not running)")
        print("\n[5/6] LLM Model Test — SKIPPED (Ollama not running)")
        checks["embedding"] = False
        checks["llm"] = False

    # 6. ChromaDB
    print("\n[6/6] ChromaDB Status")
    checks["chromadb"] = check_chromadb()

    # Summary
    print("\n" + "=" * 60)
    print("  VERIFICATION SUMMARY")
    print("=" * 60)
    all_ok = True
    for name, ok in checks.items():
        status = "✅" if ok else "❌"
        print(f"  {status} {name}")
        if not ok:
            all_ok = False

    if all_ok:
        print("\n  🎉 All checks passed! You're ready to go.")
    else:
        print("\n  ⚠️  Some checks failed. Fix the issues above before proceeding.")

    print("=" * 60)


if __name__ == "__main__":
    main()
