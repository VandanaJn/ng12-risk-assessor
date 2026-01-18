import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except ImportError:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_vertexai import VertexAIEmbeddings

# Note: langchain_chroma is the new standard, but user might have older env. Using generic import if needed or specific.
# If langchain_chroma is not installed, fallback might be needed or just use langchain_community.vectorstores using Chroma.
# For this task, I'll assume standard langchain-community Chroma wrapper is fine or the new one if available.
# Actually, I'll stick to langchain_community.vectorstores for broad compatibility unless I added langchain-chroma to requirements.
# I added `langchain-community`, so:
from langchain_community.vectorstores import Chroma

# Configuration - could be moved to a config file
PDF_PATH = "app/data/ng12.pdf"
DB_PATH = "app/data/vector_store"
EMBEDDING_MODEL = "text-embedding-004"

def ingest_pdf():
    """
    Parses the NG12 PDF, creates embeddings, and stores them in ChromaDB.
    """
    if not os.path.exists(PDF_PATH):
        print(f"Error: PDF not found at {PDF_PATH}")
        return

    print("Loading PDF...")
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages.")

    print("Splitting text...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} text chunks.")

    print("Initializing Embeddings (Vertex AI)...")
    # Ensure GOOGLE_APPLICATION_CREDENTIALS is set in environment
    # Explicitly set location and project to ensure correct routing
    embeddings = VertexAIEmbeddings(
        model_name=EMBEDDING_MODEL, 
        location="us-central1",
        project="ng12-cancer-risk-assessor"
    )

    print("Creating Vector Store...")
    # Initialize empty vector store first
    vector_store = Chroma(
        embedding_function=embeddings,
        persist_directory=DB_PATH,
        collection_name="ng12_guidelines"
    )
    
    # Process in batches to avoid 250 instance API limit
    batch_size = 100
    total_chunks = len(chunks)
    
    for i in range(0, total_chunks, batch_size):
        batch = chunks[i : i + batch_size]
        print(f"Ingesting batch {i//batch_size + 1}: chunks {i} to {min(i+batch_size, total_chunks)}...")
        vector_store.add_documents(documents=batch)
        
    print(f"Ingestion complete. Vector store saved to {DB_PATH}")

if __name__ == "__main__":
    ingest_pdf()
