import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama

docs = []

folder_path = "docs"

for file in os.listdir(folder_path):
    if file.endswith(".pdf"):
        file_path = os.path.join(folder_path, file)

        print(f"\nLoading file: {file}")

        loader = PyPDFLoader(file_path)
        documents = loader.load()

        print(f"Pages loaded: {len(documents)}")

        docs.extend(documents)

print(f"\n✅ Total pages loaded: {len(docs)}")

# Create splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# Split documents into chunks
chunks = text_splitter.split_documents(docs)

print(f"\n✅ Total chunks created: {len(chunks)}")

# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

print("\n✅ Embedding model loaded")

test_embedding = embeddings.embed_query("What is AI?")
print(f"\nEmbedding vector length: {len(test_embedding)}")

# Create vector database from chunks
vectorstore = FAISS.from_documents(chunks, embeddings)

print("\n✅ Vector store created")

llm = ChatOllama(
    model="phi"
)

def view_stored_documents(vectorstore):
    print("\n--- STORED DOCUMENTS ---\n")

    for i, doc in enumerate(vectorstore.docstore._dict.values()):
        print(f"Doc {i+1}:")
        print(doc.page_content[:200])
        print(doc.metadata)
        print("------")

def search_similar_chunks(vectorstore, query, k=2):
    print(f"\n--- SEARCH RESULTS for: '{query}' ---\n")

    results = vectorstore.similarity_search(query, k=k)

    # for i, res in enumerate(results):
    #     print(f"Result {i+1}:\n")
    #     print(res.page_content)
    #     print("\n------------------\n")

    return results

def ask_llm(results, query, llm):
    context = "\n\n".join([r.page_content for r in results])
    sources = list(set([r.metadata.get("source", "unknown") for r in results]))
    prompt = f"""
    You are an assistant.

    Answer the question clearly and concisely using the context below.
    Do not copy text directly. Explain in your own words.

    Context:
    {context}

    Question:
    {query}
    """

    response = llm.invoke(prompt)

    print("\n--- FINAL ANSWER ---\n")
    print(response.content.strip())
    print("\n--- SOURCES ---\n")
    print(sources)

# view_stored_documents(vectorstore)

print("\n🤖 Chatbot ready! Type 'exit' to quit.\n")

while True:
    query = input("Ask something: ")

    if query.lower() == "exit":
        print("Goodbye 👋")
        break

    # Step 1: Retrieval
    results = search_similar_chunks(vectorstore, query)

    # Step 2: LLM answer
    ask_llm(results, query, llm)
