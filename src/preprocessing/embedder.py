from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding
from typing import List, Dict
import torch
import numpy as np

class EmbeddingGenerator:
    """Generate dense and sparse embeddings"""
    
    def __init__(self, dense_model: str, sparse_model: str, batch_size: int = 32):
        self.batch_size = batch_size
        
        # Check for GPU
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
        
        # Load models
        print(f"Loading dense model: {dense_model}")
        self.dense_model = SentenceTransformer(dense_model, device=self.device)
        
        print(f"Loading sparse model: {sparse_model}")
        self.sparse_model = SparseTextEmbedding(model_name=sparse_model)
    
    def generate_embeddings(self, chunks: List[Dict]) -> List[Dict]:
        """
        Generate both dense and sparse embeddings for chunks
        
        Args:
            chunks: List of chunk dicts with 'text' key
            
        Returns:
            Chunks with added 'dense_embedding' and 'sparse_embedding' keys
        """
        texts = [chunk['text'] for chunk in chunks]
        
        # Generate dense embeddings (batched)
        print(f"Generating dense embeddings for {len(texts)} chunks...")
        dense_embeddings = self.dense_model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            normalize_embeddings=True  # Important for cosine similarity
        )
        
        # Generate sparse embeddings
        print(f"Generating sparse embeddings for {len(texts)} chunks...")
        sparse_embeddings = list(self.sparse_model.embed(texts))
        
        # Add embeddings to chunks
        for i, chunk in enumerate(chunks):
            chunk['dense_embedding'] = dense_embeddings[i].tolist()
            chunk['sparse_embedding'] = self._format_sparse_vector(sparse_embeddings[i])
        
        return chunks
    
    @staticmethod
    def _format_sparse_vector(sparse_vec) -> Dict:
        """Format SPLADE output for Qdrant"""
        # SPLADE returns scipy sparse matrix or similar
        indices = sparse_vec.indices.tolist()
        values = sparse_vec.values.tolist()
        
        return {
            'indices': indices,
            'values': values
        }