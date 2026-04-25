# ================================
# 📦 IMPORT REQUIRED LIBRARIES
# ================================
import os
import streamlit as st

# LangChain components
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Local LLM (via Ollama)
from langchain_ollama import ChatOllama

# ================================
# 💬 SESSION MEMORY (CHAT HISTORY)
# ================================
if "messages" not in st.session_state:
    st.session_state.messages = []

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

    # 🗂️ Step 4: Store embeddings in FAISS (vector DB)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    return vectorstore


# ================================
# 🚀 INITIALIZE COMPONENTS
# ================================

# Load vector database (cached)
vectorstore = load_vectorstore()

# Load local LLM (runs via Ollama)
llm = ChatOllama(
    model="phi"   # lightweight model suitable for your system
)


# ================================
# 🎨 STREAMLIT UI
# ================================

# Title of the app
st.title("📄 RAG Chatbot (Local LLM)")
st.caption("Created by Ayush Saxena")

# Show previous chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Input box for user query
query = st.chat_input("Ask a question:")

# ================================
# 🔍 WHEN USER ASKS A QUESTION
# ================================
if query:
    # 1. Show user message
    st.chat_message("user").write(query)
    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    # 2. Retrieve relevant chunks
    results = vectorstore.similarity_search(query, k=2)
    context = "\n\n".join([r.page_content for r in results])

    # 3. Create prompt
    prompt = f"""
    You are a helpful assistant.

    Answer clearly in simple words using the context below.

    Context:
    {context}

    Question:
    {query}
    """

    # 4. Get LLM response
    response = llm.invoke(prompt)
    answer = response.content.strip()

    # 5. Sources
    sources = list(set([
        r.metadata.get("source", "unknown")
        for r in results
    ]))

    final_output = answer + "\n\nSources:\n" + "\n".join([f"- {s}" for s in sources])

    # assistant message
    st.chat_message("assistant").write(final_output)

    st.session_state.messages.append({
        "role": "assistant",
        "content": final_output
    })