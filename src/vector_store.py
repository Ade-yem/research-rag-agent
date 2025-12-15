"""Vector store module for LanceDB integration with LangChain."""

import os
import pyarrow as pa
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
import lancedb


class VectorStore:
    """Vector store using LanceDB for document storage and retrieval."""
    
    def __init__(self, db_path: str = "./lancedb", embedding_model: Optional[Embeddings] = None):
        """
        Initialize the vector store.
        
        Args:
            db_path: Path to the LanceDB database directory
            embedding_model: Embedding model to use. If None, tries OpenAI first, then HuggingFace
        """
        self.db_path = db_path
        self.db = lancedb.connect(db_path)
        
        # Initialize embedding model
        if embedding_model is not None:
            self.embeddings = embedding_model
        else:
            # Try OpenAI first, fallback to HuggingFace
            openai_api_key = os.getenv("OPENAI_API_KEY")
            if openai_api_key:
                self.embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
            else:
                # Use a local embedding model
                self.embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
        
        # Get embedding dimension
        test_embedding = self.embeddings.embed_query("test")
        self.embedding_dim = len(test_embedding)
        
        # Create or get table
        self.table_name = "documents"
        self._ensure_table()
    
    def _ensure_table(self):
        """Ensure the table exists, create if it doesn't."""
        if self.table_name in self.db.table_names():
            self.table = self.db.open_table(self.table_name)
            # Verify embedding dimension matches
            # If not, we'll need to recreate the table
            try:
                # Try a test search to verify compatibility
                test_embedding = [0.0] * self.embedding_dim
                _ = self.table.search(test_embedding).limit(1).to_pandas()
            except Exception:
                # Dimension mismatch, recreate table
                if self.table_name in self.db.table_names():
                    self.db.drop_table(self.table_name)
                self._create_table()
        else:
            self._create_table()
    
    def _create_table(self):
        """Create a new table with the correct embedding dimension."""
        # Create schema with dynamic embedding dimension
        schema = pa.schema([
            pa.field("vector", pa.list_(pa.float32(), self.embedding_dim)),
            pa.field("text", pa.string()),
            pa.field("filename", pa.string()),
            pa.field("page_number", pa.int32()),
            pa.field("chunk_index", pa.int32()),
            pa.field("source", pa.string()),
        ])
        self.table = self.db.create_table(self.table_name, schema=schema, mode="overwrite")
    
    def add_documents(self, documents: List[Document]) -> None:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of LangChain Document objects
        """
        if not documents:
            return
        
        # Generate embeddings for all documents
        texts = [doc.page_content for doc in documents]
        embeddings = self.embeddings.embed_documents(texts)
        
        # Prepare data for insertion
        data = []
        for doc, embedding in zip(documents, embeddings):
            data.append({
                "vector": embedding,
                "text": doc.page_content,
                "filename": doc.metadata.get("filename", "unknown"),
                "page_number": doc.metadata.get("page_number", 0),
                "chunk_index": doc.metadata.get("chunk_index", 0),
                "source": doc.metadata.get("source", "unknown"),
            })
        
        # Insert into table
        self.table.add(data)
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for similar documents using semantic similarity.
        
        Args:
            query: Query text to search for
            top_k: Number of results to return
            
        Returns:
            List of dictionaries containing matching documents with metadata
        """
        # Generate query embedding
        query_embedding = self.embeddings.embed_query(query)
        
        # Search in LanceDB
        results = self.table.search(query_embedding).limit(top_k).to_pandas()
        
        # Convert to list of dictionaries
        matches = []
        for _, row in results.iterrows():
            matches.append({
                "text": row["text"],
                "filename": row["filename"],
                "page_number": int(row["page_number"]),
                "chunk_index": int(row["chunk_index"]),
                "source": row["source"],
                "distance": float(row.get("_distance", 0.0)) if "_distance" in row else None,
            })
        
        return matches
    
    def clear(self) -> None:
        """Clear all documents from the vector store."""
        if self.table_name in self.db.table_names():
            self.db.drop_table(self.table_name)
        self._create_table()
    
    def get_all_filenames(self) -> List[str]:
        """Get list of all unique filenames in the vector store."""
        if self.table_name not in self.db.table_names():
            return []
        
        df = self.table.to_pandas()
        if df.empty:
            return []
        
        return sorted(df["filename"].unique().tolist())
