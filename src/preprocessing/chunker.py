from langchain_text_splitters import RecursiveCharacterTextSplitter

import tiktoken
from typing import List, Dict

class TextChunker:
    """Split text into semantic chunks with token-based sizing"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        # RecursiveCharacterTextSplitter with custom separators
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=self._count_tokens,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator=True
        )
    
    def _count_tokens(self, text: str) -> int:
        """Count tokens using tiktoken"""
        return len(self.tokenizer.encode(text))
    
    def chunk(self, text: str, doc_metadata: Dict) -> List[Dict]:
        """
        Split text into chunks
        
        Args:
            text: Input text
            doc_metadata: Original document metadata
            
        Returns:
            List of chunks with metadata
        """
        chunks = self.splitter.split_text(text)
        
        result = []
        for idx, chunk_text in enumerate(chunks):
            chunk = {
                'text': chunk_text,
                'chunk_index': idx,
                'total_chunks': len(chunks),
                'token_count': self._count_tokens(chunk_text),
                'source_file': doc_metadata['filename'],
                'source_path': doc_metadata['filepath'],
                'file_type': doc_metadata['file_type'],
            }
            result.append(chunk)
        
        return result