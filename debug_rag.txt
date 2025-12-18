"""
Streamlit ChatBot for Ollama (Llama 3.2) with RAG (PDF -> embeddings -> FAISS)

Features:
- Uses Ollama REST API (default: http://localhost:11434/api/generate)
- Select model (default: llama3.2:latest)
- Controls for temperature, max_tokens, top_k, top_p
- Option to stream responses progressively
- Conversation state and clear history
- RAG support: upload a PDF (e.g., Brochure-EMSI.pdf), embed with sentence-transformers, store in FAISS, retrieve top-k passages and prepend as context to prompts

How to run:
1. Install Ollama and download the model (e.g. ollama pull llama3.2).
2. Start ollama (e.g. ollama serve).
3. pip install streamlit requests sentence-transformers faiss-cpu PyPDF2
4. streamlit run streamlit_ollama_llama3.2_chatbot.py

Note: This script assumes Ollama's REST API is available at http://localhost:11434/api/generate.
If your API is on a different host/port, change API_URL below.
"""

import streamlit as st
import requests
import json
import time
import os
from typing import Dict, Any, List, Tuple

# PDF / embedding libraries
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import PyPDF2

API_URL = "http://localhost:11434/api/generate"

st.set_page_config(page_title="Ollama Llama3.2 ChatBot (RAG)", layout="wide")

# --- Sidebar controls ---
st.sidebar.header("Model & Generation Settings")
model_name = st.sidebar.text_input("Model", value="llama3.2:latest")
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=2.0, value=0.7, step=0.05)
max_tokens = st.sidebar.number_input("Max tokens", min_value=1, max_value=4096, value=512, step=1)
top_k = st.sidebar.number_input("Top-k (generation)", min_value=0, max_value=1000, value=40, step=1)
top_p = st.sidebar.slider("Top-p (nucleus sampling)", min_value=0.0, max_value=1.0, value=0.95, step=0.01)
streaming = st.sidebar.checkbox("Stream response", value=True)
clear_button = st.sidebar.button("Clear conversation")

# RAG controls
st.sidebar.markdown("---")
st.sidebar.header("RAG (Retrieval-Augmented Generation)")
use_rag = st.sidebar.checkbox("Enable RAG (use uploaded PDF as knowledge base)", value=False)
embed_model_name = st.sidebar.selectbox("Embedding model", ["all-MiniLM-L6-v2", "all-mpnet-base-v2"], index=0)
rag_top_k = st.sidebar.number_input("RAG: top-k retrieved passages", min_value=1, max_value=50, value=4, step=1)
chunk_size = st.sidebar.number_input("Chunk size (chars)", min_value=200, max_value=5000, value=1000, step=50)
chunk_overlap = st.sidebar.number_input("Chunk overlap (chars)", min_value=0, max_value=1000, value=200, step=10)

# --- Initialize session state ---
if "history" not in st.session_state:
    st.session_state.history = []  # list of (role, text)
if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None
if "embeddings" not in st.session_state:
    st.session_state.embeddings = None
if "docs" not in st.session_state:
    st.session_state.docs = []
if "embedder" not in st.session_state:
    st.session_state.embedder = None

if clear_button:
    st.session_state.history = []

# --- Helpers: PDF -> text -> chunks -> embeddings -> FAISS ---

def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PyPDF2.PdfReader(file_bytes)
    texts = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            texts.append("")
    return "\n".join(texts)


def chunk_text(text: str, size: int = 1000, overlap: int = 200) -> List[str]:
    if not text:
        return []
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = start + size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
        if start < 0:
            start = 0
        if end >= L:
            break
    return chunks


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    # normalize for cosine similarity
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    return index


def ensure_embedder(name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    if st.session_state.embedder is None or getattr(st.session_state, "embedder_name", None) != name:
        st.session_state.embedder = SentenceTransformer(name)
        st.session_state.embedder_name = name
    return st.session_state.embedder


def create_embeddings_for_docs(docs: List[str], model_name: str) -> np.ndarray:
    embedder = ensure_embedder(model_name)
    embs = embedder.encode(docs, show_progress_bar=True, convert_to_numpy=True)
    # L2-normalize for cosine similarity with faiss.IndexFlatIP
    faiss.normalize_L2(embs)
    return embs


def rag_index_from_pdf_bytes(pdf_bytes: bytes, model_name: str, size: int, overlap: int) -> Tuple[faiss.IndexFlatIP, List[str], np.ndarray]:
    # extract -> chunk -> embed -> index
    try:
        text = extract_text_from_pdf(pdf_bytes)
    except Exception:
        # PyPDF2 can accept file-like objects; try alternative
        from io import BytesIO
        text = extract_text_from_pdf(BytesIO(pdf_bytes))

    chunks = chunk_text(text, size=size, overlap=overlap)
    if not chunks:
        return None, [], None
    embs = create_embeddings_for_docs(chunks, model_name)
    index = build_faiss_index(embs.copy())
    return index, chunks, embs


def retrieve_documents(query: str, index: faiss.IndexFlatIP, docs: List[str], embedder: SentenceTransformer, top_k: int = 4) -> List[Tuple[str, float]]:
    if index is None or len(docs) == 0:
        return []
    q_emb = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, top_k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0 or idx >= len(docs):
            continue
        results.append((docs[idx], float(score)))
    return results

# --- Helpers to call Ollama API ---

def build_payload(prompt: str, model: str, temperature: float, max_tokens: int, top_k: int, top_p: float, stream: bool) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_k": top_k,
        "top_p": top_p,
        "stream": stream,
    }
    return payload


def call_ollama_sync(payload: Dict[str, Any]) -> str:
    """Call Ollama /api/generate without streaming and return the full response text."""
    resp = requests.post(API_URL, json=payload, timeout=120)
    resp.raise_for_status()
    try:
        data = resp.json()
    except ValueError:
        # Fallback to raw text
        return resp.text

    # the response payload shape can vary; try common fields
    if isinstance(data, dict):
        if "response" in data and isinstance(data["response"], str):
            return data["response"]
        if "text" in data and isinstance(data["text"], str):
            return data["text"]
        if "results" in data and isinstance(data["results"], list) and data["results"]:
            r0 = data["results"][0]
            if isinstance(r0, dict) and "response" in r0:
                return r0["response"]
    return json.dumps(data)


def call_ollama_stream(payload: Dict[str, Any]):
    """Call Ollama /api/generate with streaming enabled. Yields decoded chunks (strings)."""
    with requests.post(API_URL, json=payload, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():  # returns bytes
            if not line:
                continue
            raw = line.decode("utf-8", errors="ignore")
            # some streaming implementations prefix with "data: "; strip if present
            if raw.startswith("data: "):
                raw = raw[len("data: "):]
            try:
                obj = json.loads(raw)
            except Exception:
                # not JSON; yield raw
                yield raw
                continue
            if isinstance(obj, dict):
                # prefer incremental text fields
                for k in ("response", "text", "delta", "response.delta"):
                    if k in obj and isinstance(obj[k], str):
                        yield obj[k]
                        break
                else:
                    if "results" in obj and isinstance(obj["results"], list):
                        try:
                            txt = "".join([r.get("response", "") if isinstance(r, dict) else str(r) for r in obj["results"]])
                            if txt:
                                yield txt
                        except Exception:
                            pass
                    continue
            else:
                yield str(obj)

# --- UI layout ---
st.title("Ollama — Llama 3.2 ChatBot (Streamlit + RAG)")
col1, col2 = st.columns((3, 1))

with col1:
    # Show conversation
    st.subheader("Conversation")
    for role, text in st.session_state.history:
        if role == "user":
            st.markdown(f"*You:* {text}")
        else:
            st.markdown(f"*Assistant:* {text}")

    prompt = st.text_area("Your message", height=150)
    send = st.button("Send")

with col2:
    st.subheader("Controls")
    st.markdown("Use the controls in the sidebar to tune generation parameters.")
    st.markdown(f"*Model:* {model_name}")

# --- PDF upload / build RAG index ---
if use_rag:
    st.sidebar.markdown("Upload a PDF (e.g., Brochure-EMSI.pdf) to build the knowledge base.")
    uploaded = st.sidebar.file_uploader("Upload PDF", type=["pdf"])
    build_index_btn = st.sidebar.button("Build RAG index from uploaded PDF")

    if uploaded is not None:
        st.sidebar.markdown(f"*File:* {uploaded.name} — {uploaded.size} bytes")

    if build_index_btn and uploaded is not None:
        with st.spinner("Building RAG index (extracting, chunking, embedding)..."):
            pdf_bytes = uploaded.read()
            idx, chunks, embs = rag_index_from_pdf_bytes(pdf_bytes, embed_model_name, int(chunk_size), int(chunk_overlap))
            if idx is None:
                st.sidebar.error("Failed to extract or build index from PDF.")
            else:
                st.session_state.faiss_index = idx
                st.session_state.docs = chunks
                st.session_state.embeddings = embs
                st.session_state.embedder = ensure_embedder(embed_model_name)
                st.sidebar.success(f"Built FAISS index with {len(chunks)} chunks.")

# --- When user sends a prompt ---
if send and prompt.strip():
    user_text = prompt.strip()
    st.session_state.history.append(("user", user_text))

    # If RAG enabled and index available, retrieve top passages and prepend as context
    context_text = ""
    if use_rag and st.session_state.faiss_index is not None and st.session_state.docs:
        retriever = st.session_state.faiss_index
        embedder = ensure_embedder(embed_model_name)
        results = retrieve_documents(user_text, retriever, st.session_state.docs, embedder, top_k=int(rag_top_k))
        if results:
            context_blocks = []
            for i, (doc, score) in enumerate(results, start=1):
                # include source idx (simple)
                context_blocks.append(f"[source_{i} | score:{score:.3f}]\n{doc}\n")
            context_text = "\n".join(context_blocks)

    if context_text:
        system_prompt = (
            "You are an assistant. Use the provided CONTEXT to answer the user's question.\n"
            "If the CONTEXT does not contain the answer, be honest and say you don't know.\n\n"
            f"### CONTEXT:\n{context_text}\n"
            f"### QUESTION:\n{user_text}\n\n"
            "### ANSWER:"
        )
        prompt_to_send = system_prompt
    else:
        prompt_to_send = user_text

    payload = build_payload(
        prompt=prompt_to_send,
        model=model_name,
        temperature=float(temperature),
        max_tokens=int(max_tokens),
        top_k=int(top_k),
        top_p=float(top_p),
        stream=bool(streaming),
    )

    if streaming:
        placeholder = st.empty()
        assistant_text = ""
        # stream and update UI progressively
        try:
            for chunk in call_ollama_stream(payload):
                assistant_text += chunk
                placeholder.markdown(f"*Assistant:* {assistant_text}")
                time.sleep(0.01)
        except Exception as e:
            st.error(f"Error while streaming response: {e}")
            assistant_text += "\n[Error receiving full response]"
        st.session_state.history.append(("assistant", assistant_text))
    else:
        try:
            full = call_ollama_sync(payload)
            st.session_state.history.append(("assistant", full))
            st.experimental_rerun()
        except Exception as e:
            st.error(f"Error calling Ollama API: {e}")

# --- Footer / tips ---
st.sidebar.markdown("---")
st.sidebar.markdown("*Tips:*\n"
                    "- If Ollama is not reachable, make sure it's running and that the API URL is correct.\n"
                    "- Streaming tends to feel more interactive.\n"
                    "- Reduce max_tokens to speed up responses and reduce memory usage.\n"
                    "- For RAG: prefer concise PDF brochures; increase chunk size if you want longer context chunks.")

# End of file