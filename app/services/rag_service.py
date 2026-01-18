from typing import List
from langchain_community.vectorstores import Chroma
from langchain_google_vertexai import VertexAIEmbeddings
from app.models.models import Citation

DB_PATH = "app/data/vector_store"
EMBEDDING_MODEL = "text-embedding-004"

class RagService:
    def __init__(self):
        try:
            self.embeddings = VertexAIEmbeddings(
                model_name=EMBEDDING_MODEL, 
                location="us-central1",
                project="ng12-cancer-risk-assessor"
            )
            self.vector_store = Chroma(
                persist_directory=DB_PATH,
                embedding_function=self.embeddings,
                collection_name="ng12_guidelines"
            )
        except Exception as e:
            print(f"Warning: RAG Service failed to initialize (likely due to missing credentials or empty DB). {e}")
            self.vector_store = None

    def search(self, query: str, k: int = 5) -> List[Citation]:
        if not self.vector_store:
            return []
        
        docs = self.vector_store.similarity_search(query, k=k)
        citations = []
        for doc in docs:
            # Safely get metadata, defaulting if missing
            page = doc.metadata.get("page", 0)
            source = doc.metadata.get("source", "NG12 Guidelines")
            citations.append(Citation(
                source=source,
                page=page,
                excerpt=doc.page_content,
                chunk_id=f"page_{page}" # specific chunk id logic if needed
            ))
        return citations
