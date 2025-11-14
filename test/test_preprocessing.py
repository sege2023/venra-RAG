from unittest.mock import MagicMock, patch, mock_open
import pytest
from pathlib import Path
from src.preprocessing.loader import DocumentLoader
from src.preprocessing.parser import TextParser
from src.preprocessing.chunker import TextChunker
from src.preprocessing.embedder import EmbeddingGenerator
from src.storage.qdrant_client import QdrantStorage
from src.config import settings
import numpy as np
import json

class TestDocumentLoader:
    def setup_method(self):
        self.loader = DocumentLoader(settings.DOCUMENTS_PATH)
    
    @patch('pathlib.Path.rglob')
    def test_load_all(self, mock_rglob):
        # Setup mock files
        mock_files = [
            MagicMock(samefile=lambda x: False, suffix='.pdf', stat=lambda: MagicMock(st_size=1000), 
                     is_file=lambda: True, name='doc1.pdf', __str__=lambda x: '/path/doc1.pdf'),
            MagicMock(samefile=lambda x: False, suffix='.docx', stat=lambda: MagicMock(st_size=2000), 
                     is_file=lambda: True, name='doc2.docx', __str__=lambda x: '/path/doc2.docx')
        ]
        mock_rglob.return_value = mock_files
        
        # Mock datetime
        with patch('datetime.datetime') as mock_dt:
            mock_dt.fromtimestamp.return_value.isoformat.return_value = '2023-01-01T00:00:00'
            
            documents = self.loader.load_all()
            
            assert len(documents) == 2
            assert documents[0]['filename'] == 'doc1.pdf'
            assert documents[0]['file_type'] == '.pdf'
            assert documents[0]['size'] == 1000
            assert documents[0]['modified_date'] == '2023-01-01T00:00:00'
    
    def test_load_single(self):
        # Mock a valid file
        mock_path = MagicMock(is_file=lambda: True, stat=lambda: MagicMock(st_size=1000), 
                             suffix='.pdf', name='test.pdf', __str__=lambda x: '/path/test.pdf')
        
        with patch('pathlib.Path', return_value=mock_path), \
             patch('datetime.datetime') as mock_dt:
            
            mock_dt.fromtimestamp.return_value.isoformat.return_value = '2023-01-01T00:00:00'
            doc = self.loader.load_single('/path/test.pdf')
            
            assert doc['filename'] == 'test.pdf'
            assert doc['file_type'] == '.pdf'
    
    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            with patch('pathlib.Path.is_file', return_value=False):
                self.loader.load_single('/path/nonexistent.pdf')

class TestTextParser:
    def setup_method(self):
        self.parser = TextParser()
    
    @patch('pypdf.PdfReader')
    def test_parse_pdf(self, mock_pdf_reader):
        # Setup mock PDF content
        mock_page = MagicMock(extract_text=lambda: "Page content")
        mock_reader = MagicMock(pages=[mock_page, mock_page])
        mock_pdf_reader.return_value = mock_reader
        
        text = self.parser.parse('/path/doc.pdf', '.pdf')
        assert text == "Page content Page content"
    
    @patch('docx.Document')
    def test_parse_docx(self, mock_docx):
        # Setup mock DOCX content
        mock_paragraph = MagicMock(text="Paragraph content", _element=MagicMock())
        mock_doc = MagicMock(paragraphs=[mock_paragraph, mock_paragraph])
        mock_docx.return_value = mock_doc
        
        text = self.parser.parse('/path/doc.docx', '.docx')
        assert text == "Paragraph content Paragraph content"
    
    def test_parse_text(self):
        # Mock file read
        mock_open_func = mock_open(read_data="Test content")
        
        with patch('builtins.open', mock_open_func):
            text = self.parser.parse('/path/doc.txt', '.txt')
            assert text == "Test content"
    
    def test_parse_text_encoding(self):
        # Test encoding fallback
        mock_open_func = mock_open()
        mock_open_func.side_effect = [UnicodeDecodeError, MagicMock(read=lambda: "Fallback content")]
        
        with patch('builtins.open', mock_open_func):
            text = self.parser.parse('/path/doc.txt', '.txt')
            assert text == "Fallback content"
    
    def test_parse_unsupported(self):
        with pytest.raises(ValueError):
            self.parser.parse('/path/doc.bin', '.bin')
    
    def test_clean_text(self):
        text = "  \n   This is a test \n with multiple \n\n\n newlines   "
        cleaned = self.parser._clean_text(text)
        assert cleaned == "This is a test with multiple newlines"

class TestTextChunker:
    def setup_method(self):
        self.chunker = TextChunker()
    
    def test_chunk(self):
        # Setup mock tokenizer
        with patch('tiktoken.get_encoding', return_value=MagicMock(encode=lambda x: [0]*len(x.split()))):
            chunks = self.chunker.chunk("This is a test document. It has two sentences.", 
                                       {'filename': 'test.txt', 'filepath': '/path/test.txt'})
            
            assert len(chunks) == 2
            assert chunks[0]['text'] == "This is a test document."
            assert chunks[0]['token_count'] == 5
            assert chunks[0]['chunk_index'] == 0
            assert chunks[0]['total_chunks'] == 2

class TestEmbeddingGenerator:
    def setup_method(self):
        self.embedder = EmbeddingGenerator(
            dense_model='test_model',
            sparse_model='test_model',
            batch_size=2
        )
    
    @patch('sentence_transformers.SentenceTransformer.encode')
    @patch('fastembed.SparseTextEmbedding.embed')
    def test_generate_embeddings(self, mock_sparse_embed, mock_dense_encode):
        # Setup mock outputs
        mock_dense_encode.return_value = np.array([[0.1, 0.2], [0.3, 0.4]])
        mock_sparse_embed.return_value = [
            MagicMock(indices=np.array([1, 2]), values=np.array([0.1, 0.2])),
            MagicMock(indices=np.array([3, 4]), values=np.array([0.3, 0.4]))
        ]
        
        chunks = [{'text': 'Test 1'}, {'text': 'Test 2'}]
        result = self.embedder.generate_embeddings(chunks)
        
        assert len(result) == 2
        assert result[0]['dense_embedding'] == [0.1, 0.2]
        assert result[0]['sparse_embedding']['indices'] == [1, 2]
        assert result[0]['sparse_embedding']['values'] == [0.1, 0.2]

class TestQdrantStorage:
    def setup_method(self):
        self.storage = QdrantStorage(
            host='localhost',
            port=6333,
            collection_name='test_collection',
            vector_size=512
        )
    
    @patch('qdrant_client.QdrantClient')
    def test_create_collection(self, mock_qdrant):
        # Case 1: Collection doesn't exist
        mock_client = MagicMock()
        mock_client.get_collections.return_value.collections = []
        mock_qdrant.return_value = mock_client
        
        self.storage.create_collection()
        
        mock_client.create_collection.assert_called_once()
        
        # Case 2: Collection exists
        mock_client.get_collections.return_value.collections = [MagicMock(name='test_collection')]
        mock_client.reset_mock()
        
        self.storage.create_collection()
        
        mock_client.create_collection.assert_not_called()
    
    @patch('qdrant_client.QdrantClient')
    def test_upsert_chunks(self, mock_qdrant):
        # Setup mock client
        mock_client = MagicMock()
        mock_qdrant.return_value = mock_client
        
        # Create test chunks
        chunks = [
            {
                'text': 'Chunk 1',
                'dense_embedding': [0.1] * 512,
                'sparse_embedding': {'indices': [1], 'values': [0.1]},
                'source_file': 'test.txt',
                'source_path': '/path/test.txt',
                'chunk_index': 0,
                'total_chunks': 2,
                'token_count': 10,
                'file_type': '.txt'
            },
            {
                'text': 'Chunk 2',
                'dense_embedding': [0.2] * 512,
                'sparse_embedding': {'indices': [2], 'values': [0.2]},
                'source_file': 'test.txt',
                'source_path': '/path/test.txt',
                'chunk_index': 1,
                'total_chunks': 2,
                'token_count': 10,
                'file_type': '.txt'
            }
        ]
        
        self.storage.upsert_chunks(chunks, batch_size=1)
        
        # Verify upsert was called twice
        assert mock_client.upsert.call_count == 2
        
        # Verify payload structure
        payload = mock_client.upsert.call_args[1]['points'][0].payload
        assert payload['text'] == 'Chunk 1'
        assert payload['source_file'] == 'test.txt'
        assert payload['token_count'] == 10