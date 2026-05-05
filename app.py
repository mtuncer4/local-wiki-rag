"""
app.py - Streamlit Chat UI for Local Wikipedia RAG Assistant

Run with:
    .\.venv\Scripts\streamlit.exe run .\app.py

Features:
  - Chat interface with message history
  - Retrieved context viewer (expandable)
  - Clear chat history button
  - Warning if vector DB is not ingested
"""
import streamlit as st

from rag_engine import RAGEngine

# ──────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Local Wikipedia RAG Assistant",
    page_icon="📚",
    layout="centered",
)

# ──────────────────────────────────────────────
# Custom CSS for Modern UI
# ──────────────────────────────────────────────
st.markdown("""
<style>
    /* Gradient Header */
    .title-header {
        background: -webkit-linear-gradient(45deg, #FF6B6B, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3em;
        font-weight: 800;
        margin-bottom: 0px;
        padding-bottom: 5px;
    }
    .sub-header {
        font-size: 1.1em;
        color: #a0aab5;
        margin-bottom: 30px;
        border-bottom: 1px solid #333;
        padding-bottom: 20px;
    }
    
    /* Hide Streamlit components */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #0d1117;
        border-right: 1px solid #21262d;
    }
    
    /* Chat message styling */
    .stChatMessage {
        border-radius: 12px;
        padding: 10px 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        margin-bottom: 15px;
        border: 1px solid rgba(255,255,255,0.05);
    }
    
    /* Button enhancements */
    div.stButton > button {
        border-radius: 25px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        transition: all 0.2s ease-in-out;
        font-weight: 600;
    }
    div.stButton > button:hover {
        background-color: #4ECDC4;
        color: #1a1a2e;
        border: 1px solid #4ECDC4;
        box-shadow: 0 0 15px rgba(78, 205, 196, 0.4);
    }
    
    /* Expander modern look */
    [data-testid="stExpander"] {
        border: 1px solid rgba(255,255,255,0.1) !important;
        background-color: rgba(255,255,255,0.02) !important;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Initialize
# ──────────────────────────────────────────────

@st.cache_resource
def load_engine():
    """Load RAG engine once and cache it."""
    return RAGEngine()


engine = load_engine()

# ──────────────────────────────────────────────
# Session state
# ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# ──────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────
st.markdown('<h1 class="title-header">✨ Local AI Wiki RAG</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Ask questions about famous people and places — powered by fully local <b>Ollama</b> & <b>ChromaDB</b></p>', unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Readiness check
# ──────────────────────────────────────────────
if not engine.is_ready():
    st.error(
        "⚠️ **Vector database not found or empty.** "
        "Please run `python ingest.py` first.\n\n"
        "```powershell\n"
        ".\\.\\.venv\\Scripts\\python.exe .\\ingest.py --reset\n"
        "```"
    )
    st.stop()

st.success(f"✅ Vector DB loaded — **{engine.collection_count()}** chunks indexed.")

# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.header("Controls")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("### About")
    st.markdown(
        "This assistant answers questions about famous people and places "
        "using a **fully local** RAG pipeline.\n\n"
        "- **Embedding**: `nomic-embed-text` (Ollama)\n"
        "- **LLM**: `llama3.2:3b` (Ollama)\n"
        "- **Vector DB**: ChromaDB\n"
        "- **Data Source**: Wikipedia (ingested locally)\n"
    )
    st.divider()
    st.markdown("### Example Questions")
    example_qs = [
        "Who was Albert Einstein?",
        "Where is the Eiffel Tower?",
        "Compare Messi and Ronaldo",
        "What was the Colosseum used for?",
        "Which famous place is in Turkey?",
    ]
    for q in example_qs:
        if st.button(q, key=f"example_{q}", use_container_width=True):
            st.session_state.messages.append({"role": "user", "content": q})
            # No rerun needed here, it will trigger the generation below naturally
            # Wait, st.button itself causes a rerun. When it reruns, it hits this code.

# ──────────────────────────────────────────────
# Chat input
# ──────────────────────────────────────────────
user_input = st.chat_input("Ask about a famous person or place...")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

# ──────────────────────────────────────────────
# Chat history display
# ──────────────────────────────────────────────
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show context for assistant messages
        if msg["role"] == "assistant" and "context" in msg:
            with st.expander("📄 View Retrieved Context", expanded=False):
                # Show metadata if available (for history we didn't save entities, but we can just show chunks)
                for j, chunk in enumerate(msg["context"], 1):
                    meta = chunk.get("metadata", {})
                    distance = chunk.get("distance", 0)
                    similarity = max(0, 1 - distance) if distance else 0
                    st.markdown(f"**Chunk {j}**")
                    st.markdown(
                        f"- **Title**: {meta.get('title', 'N/A')}\n"
                        f"- **Category**: {meta.get('category', 'N/A')}\n"
                        f"- **Source**: [{meta.get('source_url', 'N/A')}]({meta.get('source_url', '#')})\n"
                        f"- **Chunk ID**: `{meta.get('chunk_id', 'N/A')}`\n"
                        f"- **Similarity**: `{similarity:.4f}`"
                    )
                    st.text(chunk.get("document", "")[:500] + ("..." if len(chunk.get("document", "")) > 500 else ""))
                    st.divider()

# ──────────────────────────────────────────────
# Generate new response
# ──────────────────────────────────────────────
if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    query = st.session_state.messages[-1]["content"]
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = engine.query(query)

        answer = result["answer"]
        context = result["context"]
        classification = result["classification"]
        entities = result["entities"]

        st.markdown(answer)

        # Show metadata
        with st.expander("📄 View Retrieved Context", expanded=False):
            if entities:
                st.markdown(f"**Detected entities**: {', '.join(e['name'] for e in entities)}")
            st.markdown(f"**Query classification**: `{classification}`")
            st.divider()
            for j, chunk in enumerate(context, 1):
                meta = chunk.get("metadata", {})
                distance = chunk.get("distance", 0)
                similarity = max(0, 1 - distance) if distance else 0
                st.markdown(f"**Chunk {j}**")
                st.markdown(
                    f"- **Title**: {meta.get('title', 'N/A')}\n"
                    f"- **Category**: {meta.get('category', 'N/A')}\n"
                    f"- **Source**: [{meta.get('source_url', 'N/A')}]({meta.get('source_url', '#')})\n"
                    f"- **Chunk ID**: `{meta.get('chunk_id', 'N/A')}`\n"
                    f"- **Similarity**: `{similarity:.4f}`"
                )
                st.text(chunk.get("document", "")[:500] + ("..." if len(chunk.get("document", "")) > 500 else ""))
                st.divider()

    # Save assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "context": context,
    })
