from pydantic_settings import BaseSettings
# from pydantic import Bas
from pathlib import Path

class Settings(BaseSettings):
    # Paths
    DOCUMENTS_PATH: Path = Path("./documents")
    
    # Qdrant
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION: str = "knowledge_base"
    
    # Embeddings
    DENSE_MODEL: str = "BAAI/bge-large-en-v1.5"
    SPARSE_MODEL: str = "prithvida/Splade_PP_en_v1"
    EMBEDDING_DIMENSION: int = 1024
    
    # Chunking
    CHUNK_SIZE: int = 1000  # tokens
    CHUNK_OVERLAP: int = 200
    
    # Processing
    BATCH_SIZE: int = 32
    
    class Config:
        env_file = ".env"

settings = Settings()