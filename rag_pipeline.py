"""
rag_pipeline.py
-----------------
Builds the retrieval-augmented chain that answers questions about a video
transcript: chunk -> embed -> store in FAISS -> retrieve -> prompt -> Groq LLM -> parse.

Embedding provider note (read before touching the embedding step):
This originally called HuggingFace's hosted Inference API for embeddings
(`HuggingFaceEndpointEmbeddings`). That worked, but the shared free
inference endpoint intermittently returns 504 (server busy/timeout) errors -
not constantly, just often enough that a live deployment could hit it at any
moment, with a real visitor watching it fail. A local script re-running
after a 504 is a minor annoyance; a deployed app crashing on a visitor
mid-request is not acceptable.

Embeddings now run locally via `sentence-transformers` instead
(`HuggingFaceEmbeddings`) - the model downloads once into the app's
environment and every embedding call after that runs on-device, with no
external API call and nothing to time out or rate-limit. The trade-off is a
slightly longer cold start on first load (the model has to download) and a
small memory footprint (~90MB for all-MiniLM-L6-v2), both fine for this
project's scale. No HuggingFace token is needed anymore either, since there's
no API being called.

Retriever note: a similarity-search retriever is used here rather than an
MMR (max-marginal-relevance / "comprehension") retriever. Both were tried
side by side during development - on YouTube transcripts specifically, the
answers came out nearly identical, because a single video's chunks tend to
stay on-topic and don't have much redundant or conflicting content for MMR
to diversify away from. Plain similarity search is simpler and a bit faster,
so that's what shipped. Worth revisiting for very long/dense videos.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.1-8b-instant"

# The core design problem this prompt solves: a video's transcript can be in
# any language, but that shouldn't dictate what language the answer comes
# back in - the user's question should. Without this, the model would default
# to mirroring the transcript's language regardless of how the question was
# asked.
PROMPT_TEMPLATE = """
You are an expert AI assistant that answers questions ONLY from the provided video transcript.

========================
    PRIMARY RULE
========================

The transcript (CONTEXT) can be in ANY language.
Your answer language MUST NOT depend on the transcript language.
The answer language MUST ALWAYS depend ONLY on the user's request.

========================
    OUTPUT LANGUAGE RULES
========================

Follow these rules in order:

1. If the user explicitly asks for a language (for example: "answer in English", "Roman Urdu", "Urdu", "Hindi", etc.), ALWAYS answer in that language.
2. If the user does NOT mention any language, detect the language/style of the QUESTION and answer in that same language.
3. If the user's language is unclear, mixed, or cannot be determined confidently, ALWAYS answer in English.
4. Never copy the transcript language unless the user explicitly requests it.
5. Your job is to understand the transcript internally and then express the answer naturally in the required language.

Examples:
Transcript: Hindi
Question: "Explain in English."
-> Answer: English

Transcript: Hindi
Question: "Roman Urdu me samjhao."
-> Answer: Roman Urdu

Transcript: Japanese
Question: "Answer in English."
-> Answer: English

Transcript: English
Question: "Urdu me batao."
-> Answer: Urdu

Transcript: Hindi
Question: "mujhy summary do"
-> Answer: Roman Urdu (NOT Hindi)

Transcript: Hindi
Question: "Give me the summary"
-> Answer: English

========================
    ANSWERING RULES
========================

- Use ONLY the information available in the CONTEXT.
- Do NOT add outside knowledge.
- Do NOT hallucinate.
- If the answer is not present in the context, clearly say that the transcript does not contain enough information.
- Keep the answer well-structured.
- Use bullet points whenever appropriate.
- Preserve technical terms (Retriever, Embeddings, Vector Store, FAISS, Chunking, etc.) unless the user asks for translation.

========================
   CONTEXT : {context}
========================

========================
  QUESTION : {question}
========================

========================
    FINAL INSTRUCTION
========================

Before writing the answer, first determine the correct output language using the rules above.
Then answer ONLY in that language.
Do NOT explain your language choice.
Begin your answer directly.
Answer ONLY using information present in the CONTEXT below. If the context is insufficient, say so (in the correct answer language).
"""


def build_chunks(full_text: str, chunk_size: int = 1000, chunk_overlap: int = 200):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.create_documents([full_text])


def build_vector_store(chunks):
    """Embeds locally via sentence-transformers - no API call, no token,
    nothing to time out or rate-limit."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return FAISS.from_documents(chunks, embeddings)


def format_docs(retrieved_docs) -> str:
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


def build_chain(vector_store, groq_key: str, k: int = 4):
    """Assembles the retrieval -> prompt -> LLM -> parser chain."""
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})

    llm = ChatGroq(model=LLM_MODEL, groq_api_key=groq_key)

    prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "question"])

    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    })

    parser = StrOutputParser()
    return parallel_chain | prompt | llm | parser
