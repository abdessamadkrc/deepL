"""
Flask ChatBot for Ollama (Llama 3.3) with RAG (PDF -> embeddings -> FAISS)

Features:
- Uses Ollama REST API (default: http://localhost:11434/api/generate)
- Select model (default: llama3.2:latest)
- Controls for temperature, max_tokens, top_k, top_p
- Option to stream responses progressively
- RAG support: upload a PDF, embed with sentence-transformers, store in FAISS, retrieve top-k passages

How to run:
1. Install Ollama and download the model (e.g. `ollama pull llama3.2`).
2. Start ollama (e.g. `ollama serve`).
3. pip install flask flask-cors requests sentence-transformers faiss-cpu PyPDF2
4. python emsi_chatbot_RAG_flask.py

The app will be available at http://localhost:5000
"""

from flask import Flask, render_template, request, jsonify, Response, stream_with_context
from flask_cors import CORS
from werkzeug.utils import secure_filename
from typing import List, Dict, Any, Tuple
import requests
import json
import os
from io import BytesIO

# PDF / embedding libraries
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import PyPDF2

app = Flask(__name__)
CORS(app) # Enable CORS for all routes
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

API_URL = "http://localhost:11434/api/generate"

# Global state (in production, use a database or Redis)
conversation_history = []
faiss_index = None
embeddings = None
docs = []
embedder = None
embedder_name = None
pdf_file_bytes = None

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


# --- Helpers: PDF -> text -> chunks -> embeddings -> FAISS ---
def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Accepts bytes and returns concatenated page text."""
    file_obj = BytesIO(file_bytes)
    reader = PyPDF2.PdfReader(file_obj)
    texts = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            texts.append("")
    return "\n\n".join(texts)


def chunk_text(text: str, size: int = 1000, overlap: int = 200) -> List[str]:
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    L = len(text)
    while start < L:
        end = min(start + size, L)
        chunk = text[start:end]
        chunks.append(chunk.strip())
        if end == L:
            break
        start = max(end - overlap, 0)
    return chunks


def build_faiss_index(embeddings: np.ndarray):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def ensure_embedder(name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    global embedder, embedder_name
    if embedder is None or embedder_name != name:
        embedder = SentenceTransformer(name)
        embedder_name = name
    return embedder


def create_embeddings_for_docs(docs: List[str], model_name: str) -> np.ndarray:
    emb = ensure_embedder(model_name)
    embs = emb.encode(docs, show_progress_bar=False, convert_to_numpy=True)
    faiss.normalize_L2(embs)
    return embs


def rag_index_from_pdf_bytes(
    pdf_bytes: bytes, model_name: str, size: int, overlap: int
) -> Tuple[Any, List[str], np.ndarray]:
    try:
        text = extract_text_from_pdf(pdf_bytes)
    except Exception as e:
        raise Exception(f"Failed to extract text from PDF: {str(e)}")

    chunks = chunk_text(text, size=size, overlap=overlap)
    if not chunks:
        return None, [], None
    embs = create_embeddings_for_docs(chunks, model_name)
    index = build_faiss_index(embs.copy())
    return index, chunks, embs


def retrieve_documents(
    query: str, index, docs: List[str], embedder: SentenceTransformer, top_k: int = 4
) -> List[Tuple[str, float]]:
    if index is None or len(docs) == 0:
        return []
    q_emb = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, top_k)
    results: List[Tuple[str, float]] = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0 or idx >= len(docs):
            continue
        results.append((docs[idx], float(score)))
    return results


# --- Helpers to call Ollama API ---
def build_payload(
    prompt: str,
    model: str,
    temperature: float,
    max_tokens: int,
    top_k: int,
    top_p: float,
    stream: bool,
) -> Dict[str, Any]:
    return {
        "model": model,
        "prompt": prompt,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_k": top_k,
        "top_p": top_p,
        "stream": stream,
    }


def call_ollama_sync(payload: Dict[str, Any]) -> str:
    """Call Ollama /api/generate without streaming and return the full response text."""
    try:
        resp = requests.post(API_URL, json=payload, timeout=120)
        resp.raise_for_status()
    except Exception as e:
        raise Exception(f"Ollama API error: {str(e)}")
    
    try:
        data = resp.json()
    except ValueError:
        return resp.text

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
    try:
        with requests.post(API_URL, json=payload, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                raw = line.decode("utf-8", errors="ignore")
                if raw.startswith("data: "):
                    raw = raw[len("data: "):]
                try:
                    obj = json.loads(raw)
                except Exception:
                    yield raw
                    continue
                if isinstance(obj, dict):
                    for k in ("response", "text", "delta", "response.delta"):
                        if k in obj and isinstance(obj[k], str):
                            yield obj[k]
                            break
                    else:
                        if "results" in obj and isinstance(obj["results"], list):
                            try:
                                txt = "".join([
                                    (r.get("response", "") if isinstance(r, dict) else str(r))
                                    for r in obj["results"]
                                ])
                                if txt:
                                    yield txt
                            except Exception:
                                pass
                else:
                    yield str(obj)
    except Exception as e:
        yield f"\n\n[Error: {str(e)}]"


def check_ollama_server(api_url: str, model: str = "llama3.2:latest", timeout: int = 30) -> Tuple[bool, str]:
    """Quick health-check: POST a minimal non-streaming request."""
    try:
        test_payload = {"model": model, "prompt": "Hello", "max_tokens": 1, "stream": False}
        resp = requests.post(api_url, json=test_payload, timeout=timeout)
        resp.raise_for_status()
        return True, ""
    except Exception as e:
        return False, str(e)


# --- Flask Routes ---
@app.route('/')
def index():
    """Render the main chatbot interface (Flask-branded)"""
    return render_template('index_flask.html')


@app.route('/health', methods=['GET'])
def health_check():
    """Check if Ollama server is reachable."""
    ok, err = check_ollama_server(API_URL, timeout=30)
    if ok:
        return jsonify({
            "status": "healthy",
            "message": f"Ollama reachable at {API_URL}"
        })
    else:
        return jsonify({
            "status": "unhealthy",
            "message": f"Ollama unreachable: {err}"
        }), 503


@app.route('/chat', methods=['POST'])
def chat():
    """Send a message and get a synchronous response."""
    global conversation_history, faiss_index, docs, embedder
    
    data = request.json
    user_text = data.get('message', '').strip()
    
    if not user_text:
        return jsonify({"error": "Message cannot be empty"}), 400
    
    model = data.get('model', 'llama3.2:latest')
    temperature = float(data.get('temperature', 0.7))
    max_tokens = int(data.get('max_tokens', 512))
    top_k = int(data.get('top_k', 40))
    top_p = float(data.get('top_p', 0.95))
    use_rag = data.get('use_rag', False)
    rag_top_k = int(data.get('rag_top_k', 4))
    
    conversation_history.append({"role": "user", "text": user_text})
    
    # RAG retrieval if enabled
    context_text = ""
    if use_rag and faiss_index is not None and docs:
        emb = ensure_embedder("all-MiniLM-L6-v2")
        results = retrieve_documents(user_text, faiss_index, docs, emb, top_k=rag_top_k)
        if results:
            context_blocks = []
            for i, (doc, score) in enumerate(results, start=1):
                context_blocks.append(f"[source_{i} | score:{score:.3f}]\n{doc}\n")
            context_text = "\n\n".join(context_blocks)
    
    if context_text:
        prompt_to_send = f"""You are an assistant. Use the provided CONTEXT to answer the user's question.
If the CONTEXT does not contain the answer, be honest and say you don't know.

### CONTEXT:
{context_text}

### QUESTION:
{user_text}

### ANSWER:"""
    else:
        prompt_to_send = user_text
    
    payload = build_payload(
        prompt=prompt_to_send,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        top_k=top_k,
        top_p=top_p,
        stream=False,
    )
    
    try:
        response_text = call_ollama_sync(payload)
        conversation_history.append({"role": "assistant", "text": response_text})
        return jsonify({"response": response_text, "role": "assistant"})
    except Exception as e:
        return jsonify({"error": str(e)}), 503


@app.route('/chat/stream', methods=['POST'])
def chat_stream():
    """Send a message and get a streaming response."""
    global conversation_history, faiss_index, docs, embedder
    
    data = request.json
    user_text = data.get('message', '').strip()
    
    if not user_text:
        return jsonify({"error": "Message cannot be empty"}), 400
    
    model = data.get('model', 'llama3.2:latest')
    temperature = float(data.get('temperature', 0.7))
    max_tokens = int(data.get('max_tokens', 512))
    top_k = int(data.get('top_k', 40))
    top_p = float(data.get('top_p', 0.95))
    use_rag = data.get('use_rag', False)
    rag_top_k = int(data.get('rag_top_k', 4))
    
    conversation_history.append({"role": "user", "text": user_text})
    
    # RAG retrieval if enabled
    context_text = ""
    if use_rag and faiss_index is not None and docs:
        emb = ensure_embedder("all-MiniLM-L6-v2")
        results = retrieve_documents(user_text, faiss_index, docs, emb, top_k=rag_top_k)
        if results:
            context_blocks = []
            for i, (doc, score) in enumerate(results, start=1):
                context_blocks.append(f"[source_{i} | score:{score:.3f}]\n{doc}\n")
            context_text = "\n\n".join(context_blocks)
    
    if context_text:
        prompt_to_send = f"""You are an assistant. Use the provided CONTEXT to answer the user's question.
If the CONTEXT does not contain the answer, be honest and say you don't know.

### CONTEXT:
{context_text}

### QUESTION:
{user_text}

### ANSWER:"""
    else:
        prompt_to_send = user_text
    
    payload = build_payload(
        prompt=prompt_to_send,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        top_k=top_k,
        top_p=top_p,
        stream=True,
    )
    
    def generate():
        full_response = ""
        for chunk in call_ollama_stream(payload):
            full_response += chunk
            yield chunk
        conversation_history.append({"role": "assistant", "text": full_response})
    
    return Response(stream_with_context(generate()), mimetype='text/plain')


@app.route('/rag/upload', methods=['POST'])
def upload_pdf():
    """Upload a PDF file for RAG indexing."""
    global pdf_file_bytes
    
    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
    
    if not file.filename.endswith('.pdf'):
        return jsonify({"error": "Only PDF files are allowed"}), 400
    
    pdf_file_bytes = file.read()
    
    return jsonify({
        "status": "uploaded",
        "filename": secure_filename(file.filename),
        "size": len(pdf_file_bytes),
        "message": "PDF uploaded successfully. Use /rag/build to build the index."
    })


@app.route('/rag/build', methods=['POST'])
def build_rag_index():
    """Build RAG index from uploaded PDF."""
    global pdf_file_bytes, faiss_index, docs, embeddings, embedder
    
    if pdf_file_bytes is None:
        return jsonify({"error": "No PDF uploaded. Please upload a PDF first using /rag/upload"}), 400
    
    data = request.json or {}
    embed_model_name = data.get('embed_model_name', 'all-MiniLM-L6-v2')
    chunk_size = int(data.get('chunk_size', 1000))
    chunk_overlap = int(data.get('chunk_overlap', 200))
    
    try:
        idx, chunks, embs = rag_index_from_pdf_bytes(
            pdf_file_bytes,
            embed_model_name,
            chunk_size,
            chunk_overlap
        )
        
        if idx is None:
            return jsonify({"error": "Failed to build index from PDF"}), 500
        
        faiss_index = idx
        docs = chunks
        embeddings = embs
        embedder = ensure_embedder(embed_model_name)
        
        return jsonify({"status": "success", "num_chunks": len(chunks)})
    except Exception as e:
        return jsonify({"error": f"Error building RAG index: {str(e)}"}), 500


@app.route('/history', methods=['GET'])
def get_history():
    """Get conversation history."""
    return jsonify({"history": conversation_history})


@app.route('/history', methods=['DELETE'])
def clear_history():
    """Clear conversation history."""
    global conversation_history
    conversation_history = []
    return jsonify({"status": "success", "message": "Conversation history cleared"})


if __name__ == "__main__":
    print("Starting Flask ChatBot server...")
    print(f"Server will be available at http://localhost:5000")
    print(f"Make sure Ollama is running at {API_URL}")
    app.run(host='0.0.0.0', port=5000, debug=True)
