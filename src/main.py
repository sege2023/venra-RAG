from pathlib import Path
from src.config import settings
from src.preprocessing.loader import DocumentLoader
from src.preprocessing.parser import TextParser
from src.preprocessing.chunker import TextChunker
from src.preprocessing.embedder import EmbeddingGenerator
from src.storage.qdrant_client import QdrantStorage
from typing import List, Dict
import time

class PreprocessingPipeline:
    """Main RAG preprocessing pipeline"""
    
    def __init__(self):
        self.loader = DocumentLoader(settings.DOCUMENTS_PATH)
        self.parser = TextParser()
        self.chunker = TextChunker(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP
        )
        self.embedder = EmbeddingGenerator(
            dense_model=settings.DENSE_MODEL,
            sparse_model=settings.SPARSE_MODEL,
            batch_size=settings.BATCH_SIZE
        )
        self.storage = QdrantStorage(
            host=settings.QDRANT_HOST,
            port=settings.QDRANT_PORT,
            collection_name=settings.QDRANT_COLLECTION,
            vector_size=settings.EMBEDDING_DIMENSION
        )
    
    def run(self):
        """Execute full preprocessing pipeline"""
        print("=" * 50)
        print("RAG PREPROCESSING PIPELINE")
        print("=" * 50)
        
        start_time = time.time()
        
        # Step 1: Load documents
        print("\n[1/6] Loading documents...")
        documents = self.loader.load_all()
        print(f"Found {len(documents)} documents")
        
        if not documents:
            print("No documents found. Exiting.")
            return
        
        # Step 2: Initialize Qdrant
        print("\n[2/6] Setting up Qdrant collection...")
        self.storage.create_collection()
        
        # Step 3-6: Process each document
        all_chunks = []
        
        for idx, doc in enumerate(documents, 1):
            print(f"\n[3/6] Processing document {idx}/{len(documents)}: {doc['filename']}")
            
            try:
                # Parse
                print("  - Parsing text...")
                text = self.parser.parse(doc['filepath'], doc['file_type'])
                print(f"  - Extracted {len(text)} characters")
                
                # Chunk
                print("  - Chunking text...")
                chunks = self.chunker.chunk(text, doc)
                print(f"  - Created {len(chunks)} chunks")
                
                all_chunks.extend(chunks)
                
            except Exception as e:
                print(f"  ✗ Error processing {doc['filename']}: {e}")
                continue
        
        if not all_chunks:
            print("\nNo chunks created. Exiting.")
            return
        
        # Step 4: Generate embeddings (batched for all chunks)
        print(f"\n[4/6] Generating embeddings for {len(all_chunks)} chunks...")
        all_chunks = self.embedder.generate_embeddings(all_chunks)
        
        # Step 5: Upload to Qdrant
        print(f"\n[5/6] Uploading to Qdrant...")
        self.storage.upsert_chunks(all_chunks)
        
        # Step 6: Summary
        elapsed = time.time() - start_time
        print("\n" + "=" * 50)
        print("PIPELINE COMPLETE!")
        print("=" * 50)
        print(f"Documents processed: {len(documents)}")
        print(f"Total chunks: {len(all_chunks)}")
        print(f"Time elapsed: {elapsed:.2f}s")
        print(f"Collection: {settings.QDRANT_COLLECTION}")
        print("=" * 50)

if __name__ == "__main__":
    pipeline = PreprocessingPipeline()
    pipeline.run()
