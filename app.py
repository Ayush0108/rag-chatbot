# ================================
# 📦 IMPORT REQUIRED LIBRARIES
# ================================
import os
import streamlit as st
import tempfile

# LangChain components
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq


# Local LLM (via Ollama)
from langchain_ollama import ChatOllama

# ================================
# 💬 SESSION MEMORY (CHAT HISTORY)
# ================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore_updated" not in st.session_state:
    st.session_state.vectorstore_updated = False

# ================================
# ⚡ LOAD & PROCESS DOCUMENTS (CACHED)
# ================================
# This function runs ONLY once (thanks to cache)
# It loads PDFs → splits into chunks → converts to embeddings → stores in FAISS


@st.cache_resource
def load_vectorstore():
    docs = []
    folder_path = "docs"

    # 📄 Step 1: Load all PDFs
    for file in os.listdir(folder_path):
        if file.endswith(".pdf"):
            file_path = os.path.join(folder_path, file)
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            docs.extend(documents)

    # ✂️ Step 2: Split text into smaller chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,       # size of each chunk
        chunk_overlap=150     # overlap to preserve context
    )

    chunks = text_splitter.split_documents(docs)

    # 🔢 Step 3: Convert text → embeddings (numbers)
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    return FAISS.from_documents(chunks, embeddings)


vectorstore = load_vectorstore()

# ================================
# 🤖 LLM
# ================================

# llm = ChatOllama(model="phi")
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

# ================================
# 🎨 UI
# ================================

st.title("📄 RAG Chatbot (Local LLM)")
st.caption("Created by Ayush Saxena")

st.sidebar.title("Controls")

if st.sidebar.button("Reset Knowledge Base"):
    st.session_state.vectorstore_updated = False
    st.rerun()


# ================================
# 📤 FILE UPLOAD (UI FIRST)
# ================================
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

# PROCESS UPLOAD (AFTER UI)
if uploaded_file is not None and not st.session_state.vectorstore_updated:

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_path = tmp_file.name

    loader = PyPDFLoader(temp_path)
    new_docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=150
    )

    new_chunks = text_splitter.split_documents(new_docs)

    vectorstore.add_documents(new_chunks)

    st.session_state.vectorstore_updated = True

    st.success(f"{uploaded_file.name} added successfully!")


# ================================
# 💬 CHAT UI
# ================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])


query = st.chat_input("Ask a question:")


# ================================
# 🔍 RAG PIPELINE
# ================================
if query:

    st.chat_message("user").write(query)

    results = vectorstore.similarity_search(query, k=2)
    context = "\n\n".join([r.page_content for r in results])

    prompt = f"""
    You are a helpful AI assistant.

    Answer the question in a **detailed and easy-to-understand way**.

    Rules:
    - Use simple language
    - Explain properly in 4–8 lines minimum
    - Do not give one-line answers
    - If context is small, expand using reasoning but stay factual
    - Do not mention "context"

    Context:
    {context}

    Question:
    {query}

    Answer:
    """

    response = llm.invoke(prompt)
    answer = response.content.strip()

    sources = list(set([r.metadata.get("source", "unknown") for r in results]))

    final_output = answer + "\n\nSources:\n" + "\n".join([f"- {s}" for s in sources])

    st.chat_message("assistant").write(final_output)

    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    st.session_state.messages.append({
        "role": "assistant",
        "content": final_output
    })