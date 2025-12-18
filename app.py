import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Page Config
st.set_page_config(page_title="EMSI RAG Chatbot", layout="wide")

# Sidebar for Parameters
st.sidebar.title("Model Parameters")
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.7, step=0.1)
max_tokens = st.sidebar.number_input("Max Tokens", min_value=100, max_value=4096, value=2048, step=100)
top_p = st.sidebar.slider("Top P", min_value=0.0, max_value=1.0, value=0.9, step=0.1)
top_k = st.sidebar.number_input("Top K", min_value=1, max_value=100, value=40, step=1)

# Constants
PDF_PATH = "samad_venv/antigravity/Brochure-EMSI.pdf"
PERSIST_DIRECTORY = "chroma_db"
MODEL_NAME = "llama3.2:1latest"

@st.cache_resource
def load_and_process_pdf():
    if not os.path.exists(PDF_PATH):
        st.error(f"PDF not found at {PDF_PATH}")
        return None
    
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)
    
    # Use Ollama embeddings
    embeddings = OllamaEmbeddings(model=MODEL_NAME)
    
    # Create Vector Store
    vectordb = Chroma.from_documents(
        documents=texts, 
        embedding=embeddings,
        persist_directory=PERSIST_DIRECTORY
    )
    return vectordb

def get_qa_chain(vectordb):
    llm = ChatOllama(
        model=MODEL_NAME,
        temperature=temperature,
        num_predict=max_tokens,
        top_p=top_p,
        top_k=top_k
    )
    
    template = """Use the following pieces of context to answer the question at the end. 
    If you don't know the answer, just say that you don't know, don't try to make up an answer. 
    Use three sentences maximum and keep the answer as concise as possible. 
    Always say "thanks for asking!" at the end of the answer. 
    
    {context}
    
    Question: {question}
    Helpful Answer:"""
    
    QA_CHAIN_PROMPT = PromptTemplate.from_template(template)
    
    qa_chain = RetrievalQA.from_chain_type(
        llm,
        retriever=vectordb.as_retriever(),
        return_source_documents=True,
        chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
    )
    return qa_chain

st.title("🤖 EMSI Brochure Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Initialize RAG
with st.spinner("Loading and processing PDF... This might take a moment on first run."):
    vectordb = load_and_process_pdf()

if vectordb:
    qa_chain = get_qa_chain(vectordb)

    # Chat Input
    if prompt := st.chat_input("Ask something about EMSI..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = qa_chain.invoke({"query": prompt})
                answer = response["result"]
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
