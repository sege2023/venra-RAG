from pathlib import Path
from typing import List, Dict, Any
# import magic
from datetime import datetime

class DocumentLoader:
    """Load documents from local filesystem"""
    
    SUPPORTED_EXTENSIONS = {'.pdf', '.docx', '.txt', '.md'}
    
    def __init__(self, base_path: Path):
        self.base_path = Path(base_path)
        
    def load_all(self) -> List[Dict[str, Any]]:
        """
        Load all supported documents from base_path
        
        Returns:
            List of dicts with keys: filepath, filename, file_type, size, modified_date
        """
        documents = []
        
        for filepath in self.base_path.rglob('*'):
            if filepath.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                doc_info = {
                    'filepath': str(filepath),
                    'filename': filepath.name,
                    'file_type': filepath.suffix.lower(),
                    'size': filepath.stat().st_size,
                    'modified_date': datetime.fromtimestamp(filepath.stat().st_mtime).isoformat()
                }
                documents.append(doc_info)
        
        return documents
    
    def load_single(self, filepath: str) -> Dict[str, Any]:
        """Load a single document"""
        path = Path(filepath)
        
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {filepath}")
        
        return {
            'filepath': str(path),
            'filename': path.name,
            'file_type': path.suffix.lower(),
            'size': path.stat().st_size,
            'modified_date': datetime.fromtimestamp(path.stat().st_mtime).isoformat()
        }