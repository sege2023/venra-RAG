from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance, PointStruct,
    SparseVectorParams, SparseIndexParams
)
from typing import List, Dict
import uuid

class QdrantStorage:
    """Handle Qdrant vector database operations"""
    
    def __init__(self, host: str, port: int, collection_name: str, vector_size: int):
        self.client = QdrantClient(host=host, port=port)
        self.collection_name = collection_name
        self.vector_size = vector_size
        
    def create_collection(self):
        """Create collection with hybrid search support"""
        # Check if collection exists
        collections = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)
        
        if exists:
            print(f"Collection '{self.collection_name}' already exists")
            return
        
        print(f"Creating collection '{self.collection_name}'...")
        
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE
                )
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(
                    index=SparseIndexParams()
                )
            }
        )
        
        print("Collection created successfully!")
    
    def upsert_chunks(self, chunks: List[Dict], batch_size: int = 100):
        """
        Upload chunks to Qdrant
        
        Args:
            chunks: List of chunks with embeddings
            batch_size: Number of points to upload at once
        """
        total = len(chunks)
        print(f"Uploading {total} chunks to Qdrant...")
        
        for i in range(0, total, batch_size):
            batch = chunks[i:i + batch_size]
            points = []
            
            for chunk in batch:
                point = PointStruct(
                    id=str(uuid.uuid4()),
                    vector={
                        "dense": chunk['dense_embedding'],
                        "sparse": chunk['sparse_embedding']
                    },
                    payload={
                        'text': chunk['text'],
                        'source_file': chunk['source_file'],
                        'source_path': chunk['source_path'],
                        'chunk_index': chunk['chunk_index'],
                        'total_chunks': chunk['total_chunks'],
                        'token_count': chunk['token_count'],
                        'file_type': chunk['file_type']
                    }
                )
                points.append(point)
            
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            
            print(f"Uploaded {min(i + batch_size, total)}/{total} chunks")