"""
app.py
------
YouTube Video Chat - ask questions about any YouTube video's content.

Streamlit front-end wired to transcript_fetcher.py and rag_pipeline.py.
Handles automatic transcript fetching with a manual-paste fallback, builds
the RAG chain once per video (cached in session state), and provides a
chat-style Q&A interface.

Note: embeddings run locally via sentence-transformers (no API key needed).
Only a Groq API key is required, for answer generation.
"""

import os
import streamlit as st

from transcript_fetcher import extract_video_id, fetch_transcript, TranscriptUnavailable
from rag_pipeline import build_chunks, build_vector_store, build_chain

st.set_page_config(
    page_title="YouTube Video Chat — RAG",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------- #
def get_key(name: str):
    """Streamlit secrets first (cloud), then environment variable (local)."""
    key = None
    try:
        key = st.secrets.get(name)
    except Exception:
        key = None
    if not key:
        key = os.environ.get(name)
    return key


def init_session_state():
    defaults = {
        "chain": None,
        "video_id": None,
        "num_chunks": 0,
        "messages": [],
        "awaiting_manual_transcript": False,
        "pending_video_id": None,
        "transcript_language": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_video():
    st.session_state.chain = None
    st.session_state.video_id = None
    st.session_state.num_chunks = 0
    st.session_state.messages = []
    st.session_state.awaiting_manual_transcript = False
    st.session_state.pending_video_id = None
    st.session_state.transcript_language = None


def process_transcript(full_text: str, video_id: str, k: int, groq_key: str):
    if not full_text or not full_text.strip():
        st.error("The transcript is empty - nothing to process.")
        return

    with st.spinner("Splitting transcript into chunks..."):
        chunks = build_chunks(full_text)

    with st.spinner(f"Embedding {len(chunks)} chunks locally and building the vector index..."):
        vector_store = build_vector_store(chunks)

    chain = build_chain(vector_store, groq_key, k=k)

    st.session_state.chain = chain
    st.session_state.video_id = video_id
    st.session_state.num_chunks = len(chunks)
    st.session_state.messages = []
    st.session_state.awaiting_manual_transcript = False
    st.session_state.pending_video_id = None

    st.success(f"Video processed into **{len(chunks)} chunks** — ready for questions.")


init_session_state()

# --------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## 🎬 YouTube Video Chat")
    st.caption("Ask questions about any YouTube video, grounded in its own transcript")

    groq_key = get_key("GROQ_API_KEY")

    if groq_key:
        st.success("Groq API key loaded", icon="✅")
    else:
        st.error("Missing GROQ_API_KEY", icon="⚠️")
        st.caption(
            "Add it to `.streamlit/secrets.toml` locally, or under "
            "**App settings → Secrets** on Streamlit Cloud."
        )

    st.divider()

    st.markdown("### ⚙️ Settings")
    top_k = st.slider(
        "Chunks retrieved per question (k)",
        min_value=1, max_value=10, value=4,
        help="How many transcript chunks are pulled in as context for each answer.",
    )

    st.divider()

    with st.expander("ℹ️ How this works"):
        st.markdown(
            """
1. **Transcript fetch** — pulled directly from YouTube's captions, with retries on temporary failures.
2. **Chunking** — the transcript is split into overlapping windows (~1000 characters).
3. **Embedding** — each chunk becomes a vector, computed **locally** (`all-MiniLM-L6-v2`, no external API call).
4. **Indexing** — vectors are stored in a FAISS similarity index.
5. **Retrieval** — your question is matched against the most relevant chunks.
6. **Generation** — `llama-3.1-8b-instant` (via Groq) answers using only those chunks, in the same language as your question.
            """
        )

    with st.expander("⚠️ Limitations & design notes"):
        st.markdown(
            """
- **No proxy service.** Requests go directly to YouTube with retry logic. A free proxy
  was tested during development but got rate-limited just as fast as a direct request —
  not worth the added complexity for this scale.
- **Embeddings run locally**, not through HuggingFace's hosted API. The hosted endpoint was
  used initially, but it returns intermittent `504` errors under load — fine for a script you
  re-run yourself, not acceptable for a live app a visitor might hit at the wrong moment.
  Running the model locally removes that external dependency entirely (at the cost of a
  slightly longer first load, while the model downloads).
- **Some videos have no captions.** When that happens, or when YouTube rate-limits the
  request after all retries, you'll be asked to paste the transcript manually instead
  of the app crashing.
- **Retrieval, not full-transcript reading.** Answers are grounded in the top-k most
  relevant chunks, not the entire video — great for "what did they say about X",
  not reliable for exhaustive counting across the whole transcript.
- **Answer language follows the question**, not the transcript — ask in Roman Urdu about
  an English video and the answer comes back in Roman Urdu.
            """
        )

    st.divider()
    st.caption("Built with LangChain · FAISS · Groq · Streamlit")
    st.caption("[View source on GitHub](https://github.com/)")

# --------------------------------------------------------------------- #
# Main header
# --------------------------------------------------------------------- #
st.title("🎬 YouTube Video Chat")
st.markdown(
    "Paste a YouTube link, and ask questions about what's actually said in the video — "
    "answers are grounded in the transcript, with automatic language matching."
)

if not groq_key:
    st.stop()

# --------------------------------------------------------------------- #
# Video input
# --------------------------------------------------------------------- #
col1, col2 = st.columns([4, 1])
with col1:
    user_input = st.text_input(
        "YouTube video URL or ID",
        placeholder="https://www.youtube.com/watch?v=... or just the video ID",
    )
with col2:
    st.write("")
    st.write("")
    process_clicked = st.button("Process Video", use_container_width=True, type="primary")

if process_clicked and user_input:
    video_id = extract_video_id(user_input)

    if video_id == st.session_state.video_id and st.session_state.chain is not None:
        st.info("This video is already processed — ask away below.", icon="✅")
    else:
        try:
            with st.spinner("Fetching transcript from YouTube..."):
                language, full_text = fetch_transcript(video_id)
            st.session_state.transcript_language = language
            process_transcript(full_text, video_id, top_k, groq_key)
        except TranscriptUnavailable as e:
            st.session_state.awaiting_manual_transcript = True
            st.session_state.pending_video_id = video_id
            st.warning(str(e), icon="⚠️")

# --------------------------------------------------------------------- #
# Manual transcript fallback
# --------------------------------------------------------------------- #
if st.session_state.awaiting_manual_transcript:
    st.markdown("### 📋 Paste transcript manually")
    st.caption(
        "Open the video on YouTube → click the **···** menu below the video → "
        "**Show transcript** → copy the text and paste it here."
    )
    manual_text = st.text_area("Transcript text", height=200)
    if st.button("Use this transcript"):
        process_transcript(
            manual_text,
            st.session_state.pending_video_id,
            top_k, groq_key,
        )
        st.rerun()

# --------------------------------------------------------------------- #
# Chat interface
# --------------------------------------------------------------------- #
if st.session_state.chain is not None:
    st.divider()
    top_row_l, top_row_r = st.columns([5, 1])
    with top_row_l:
        st.caption(
            f"Chatting about video `{st.session_state.video_id}` "
            f"({st.session_state.num_chunks} chunks indexed)"
        )
    with top_row_r:
        if st.button("🗑️ Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_query := st.chat_input("Ask a question about this video..."):
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = st.session_state.chain.invoke(user_query)
                except Exception as e:  # noqa: BLE001
                    answer = f"⚠️ Error generating an answer: {e}"
            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
elif not st.session_state.awaiting_manual_transcript:
    st.info("👆 Paste a YouTube link above and click **Process Video** to get started.")
