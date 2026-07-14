# 🎬 YouTube Video Chat - RAG over Video Transcripts

Ask questions about any YouTube video and get answers grounded in what's actually said in it, no more scrubbing through a 40-minute video to find one explanation. Built with LangChain, FAISS, and Groq's LLaMA models.

**🔗 Live demo:** _(https://rag-chat-yt.streamlit.app/)[add your Streamlit Cloud link here after deploying]_

---

## ✨ Features

- **Just paste a link**, full URL or bare video ID both work
- **Automatic transcript fetching** with retry logic for temporary rate limits, and a **manual paste fallback** if YouTube blocks the request or the video has no captions
- **Chat interface** with full conversation history
- **Language-aware answers**, the model answers in whatever language the *question* is asked in, regardless of what language the transcript itself is in (e.g. an English video, asked about in Roman Urdu, gets answered in Roman Urdu)
- **Session-level caching**, a video's transcript is only chunked and embedded once; follow-up questions don't rebuild the index
- **Adjustable retrieval depth**, a sidebar slider controls how many transcript chunks get pulled in as context per question

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[YouTube URL / ID] --> B[Fetch Transcript]
    B -->|fails after retries| C[Manual Paste Fallback]
    B -->|success| D[Chunk Transcript]
    C --> D
    D --> E[Embed Chunks<br/>all-MiniLM-L6-v2]
    E --> F[FAISS Vector Index]
    G[User Question] --> H[Similarity Search<br/>top-k chunks]
    F --> H
    H --> I[Language-Aware Prompt]
    I --> J[Generate Answer<br/>llama-3.1-8b-instant via Groq]
    J --> K[Answer]
```

**Pipeline stages:**

1. **Transcript fetch**, `transcript_fetcher.py` pulls captions directly from YouTube, retrying on transient failures. If captions are disabled or every retry fails, the app asks the user to paste the transcript instead of crashing.
2. **Chunking**, the transcript is split into ~1000-character windows with 200-character overlap.
3. **Embedding**, each chunk is converted into a vector via a HuggingFace sentence-transformer.
4. **Indexing**, vectors go into an in-memory FAISS index.
5. **Retrieval**, the question is matched against the top-k most relevant chunks.
6. **Generation**, Groq's `llama-3.1-8b-instant` answers using only those chunks, in the same language the question was asked in.

---

## 📁 Project Structure

```
yt-rag-chat/
├── app.py                          # Streamlit UI (entry point)
├── rag_pipeline.py                 # Chunking / embedding / retrieval / prompt / chain
├── transcript_fetcher.py           # YouTube transcript fetching + retry + fallback
├── requirements.txt
├── LICENSE
├── .gitignore
└── .streamlit/
    ├── config.toml                 # Theme
    └── secrets.toml.example        # Template, copy to secrets.toml, never commit the real one
```

---

## 🚀 Running Locally

**1. Clone and install dependencies**

```bash
git clone https://github.com/HananAIBuilds/yt-rag-chat.git
cd yt-rag-chat
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Add your API keys**

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# then edit .streamlit/secrets.toml and paste your keys
```

You'll need two free-tier keys:
- **Groq API key**, [console.groq.com](https://console.groq.com) (used for the LLM)
- **HuggingFace token**, [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (used for embeddings)

**3. Run the app**

```bash
streamlit run app.py
```

---

## ☁️ Deploying to Streamlit Cloud

1. Push this repo to GitHub (`.streamlit/secrets.toml` is already in `.gitignore`, don't commit it).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select your repo, branch, and `app.py` as the entry point.
3. Under **Advanced settings → Secrets**, paste:
   ```toml
   GROQ_API_KEY = "your-groq-api-key-here"
   HF_TOKEN = "your-huggingface-token-here"
   ```
4. Deploy.

---

## ⚠️ Design Decisions & Known Limitations

A few real problems came up while building this, and how they got handled:

**No proxy service, by design.** The first version routed transcript requests through a proxy to get around YouTube rate-limiting a single server IP. In practice this made things worse, the free-tier proxy pool was shared across many other users, so it got rate-limited just as fast as (sometimes faster than) hitting YouTube directly. It was removed in favor of a direct request with retry logic (3 attempts, backing off between them). This also fits the deployment model better: once this app is live, each visitor's session effectively spreads requests out naturally, whereas a shared proxy concentrates them.

**Manual transcript fallback instead of crashing.** If a video has captions disabled, or the automatic fetch fails after all retries, the app doesn't error out, it shows a text box for the user to paste the transcript in themselves (copied from YouTube's own "Show transcript" panel). This keeps the tool usable regardless of what YouTube is doing on a given day, and it means the rest of the pipeline gets exercised either way.

**Retrieval reflects the top-k chunks, not the full transcript.** Like any RAG system, this answers from the most relevant chunks it retrieves, not by reading the entire transcript every time. That's a good fit for "what did they say about X" questions, but not for exhaustively counting or summarizing every single point made across a long video.

**Similarity search over MMR retrieval.** An MMR ("diversity-aware") retriever was tested alongside plain similarity search. On YouTube transcripts specifically, the two produced nearly identical answers, a single video tends to stay on-topic, so there isn't much redundant content for MMR's diversity mechanism to filter out. Plain similarity search was kept since it's simpler and marginally faster; MMR may be worth revisiting for longer, more meandering videos.

**Answer language follows the question, not the transcript.** This needed a fairly explicit prompt, since the default behavior of most LLMs is to mirror whatever language the provided context is in. The prompt in `rag_pipeline.py` spells out the language rules directly, with examples, so a Hindi-language video can be asked about in Roman Urdu and get answered in Roman Urdu rather than switching to Devanagari script.

---

## 🧰 Tech Stack

| Layer | Tool |
|---|---|
| UI | Streamlit |
| Orchestration | LangChain (LCEL chains) |
| Embeddings | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` |
| Generation | Groq (`llama-3.1-8b-instant`) |
| Vector search | FAISS |
| Transcript source | `youtube-transcript-api` |

---

## 🗺️ Possible Next Steps

- Persist processed videos so the same video doesn't need re-embedding across sessions/restarts
- Add an MMR retriever toggle for longer videos where topic diversity might matter more
- Support playlist-level chat (index multiple videos, cite which one an answer came from)
- Add timestamp citations so an answer can link back to the moment in the video it came from

---

## 📜 License

MIT — see [LICENSE](LICENSE).
