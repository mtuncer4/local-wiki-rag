"""
Configuration for Local Wikipedia RAG Assistant.
Contains entity lists, model settings, chunking parameters, and paths.
"""
import os

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_PEOPLE_DIR = os.path.join(DATA_DIR, "raw", "people")
RAW_PLACES_DIR = os.path.join(DATA_DIR, "raw", "places")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")

# ──────────────────────────────────────────────
# Ollama Settings (localhost only)
# ──────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2:3b"

# ──────────────────────────────────────────────
# ChromaDB Settings
# ──────────────────────────────────────────────
CHROMA_COLLECTION_NAME = "wiki_rag"

# ──────────────────────────────────────────────
# Chunking Settings (word-based)
# ──────────────────────────────────────────────
CHUNK_SIZE = 200   # words per chunk
CHUNK_OVERLAP = 50  # overlapping words between chunks

# ──────────────────────────────────────────────
# Retrieval Settings
# ──────────────────────────────────────────────
TOP_K = 20

# ──────────────────────────────────────────────
# Wikipedia API
# ──────────────────────────────────────────────
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_USER_AGENT = "LocalWikiRAG/1.0 (university homework project)"
WIKIPEDIA_REQUEST_TIMEOUT = 30  # seconds

# ──────────────────────────────────────────────
# Famous People (20 required)
# ──────────────────────────────────────────────
FAMOUS_PEOPLE = [
    # 10 required
    "Albert Einstein",
    "Marie Curie",
    "Leonardo da Vinci",
    "William Shakespeare",
    "Ada Lovelace",
    "Nikola Tesla",
    "Lionel Messi",
    "Cristiano Ronaldo",
    "Taylor Swift",
    "Frida Kahlo",
    # 10 additional
    "Isaac Newton",
    "Cleopatra",
    "Mahatma Gandhi",
    "Martin Luther King Jr.",
    "Wolfgang Amadeus Mozart",
    "Charles Darwin",
    "Galileo Galilei",
    "Nelson Mandela",
    "Pablo Picasso",
    "Alan Turing",
]

# ──────────────────────────────────────────────
# Famous Places (20 required)
# ──────────────────────────────────────────────
FAMOUS_PLACES = [
    # 10 required
    "Eiffel Tower",
    "Great Wall of China",
    "Taj Mahal",
    "Grand Canyon",
    "Machu Picchu",
    "Colosseum",
    "Hagia Sophia",
    "Statue of Liberty",
    "Pyramids of Giza",
    "Mount Everest",
    # 10 additional
    "Stonehenge",
    "Petra",
    "Angkor Wat",
    "Great Barrier Reef",
    "Chichen Itza",
    "Acropolis of Athens",
    "Niagara Falls",
    "Sahara Desert",
    "Amazon Rainforest",
    "Mount Fuji",
]
