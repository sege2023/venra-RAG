from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions, EasyOcrOptions
from docling.datamodel.base_models import InputFormat
from pathlib import Path
from typing import Optional
import re




class TextParser:
    """Extract text from various document formats using Docling."""
    pipeline_options = PdfPipelineOptions(do_ocr=True)
    pipeline_options.ocr_options = EasyOcrOptions()
    _converter: Optional[DocumentConverter] = None
    @classmethod
    def _get_converter(cls) -> DocumentConverter:
        """Initializes and returns the Docling DocumentConverter."""
        if cls._converter is None:
            # The DocumentConverter handles complex parsing (PDFs, DOCX, etc.)
            # cls._converter = DocumentConverter()
            cls._converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=cls.pipeline_options)
            }
            )
        return cls._converter
    
    @staticmethod
    def parse(filepath: str, file_type: str) -> str:
        """
        Parse document and extract text using Docling.
        
        Args:
            filepath: Path to document
            file_type: File extension (.pdf, .docx, .txt, .md)
            
        Returns:
            Extracted and cleaned text
        """
        # For simple text/markdown files, we can use the quick static method
        # For all other supported files (PDF, DOCX, etc.), we use Docling
        if file_type in ['.txt', '.md']:
            text = TextParser._parse_text(filepath)
        else:
            # Docling handles PDF, DOCX, PPTX, XLSX, etc.
            text = TextParser._parse_docling(filepath)
        
        return TextParser._clean_markdown_output(text)
    
    @staticmethod
    def _parse_docling(filepath: str) -> str:
        """Use Docling's DocumentConverter to extract content as Markdown."""
        converter = TextParser._get_converter()
        
        try:
            # Docling parses the document and gives a DoclingDocument object
            docling_document = converter.convert(filepath).document
            
            return docling_document.export_to_markdown()
            
        except Exception as e:
            # Handle potential Docling errors
            print(f"Error parsing document {filepath} with Docling: {e}")
            raise
    
    @staticmethod
    def _parse_text(filepath: str) -> str:
        """Read plain text files (kept original logic for simple files)"""
        encodings = ['utf-8', 'latin-1', 'cp1252']
        
        for encoding in encodings:
            try:
                with open(filepath, 'r', encoding=encoding) as file:
                    return file.read()
            except UnicodeDecodeError:
                continue
        
        raise ValueError(f"Could not decode file: {filepath}")
    
    @staticmethod
    def _clean_markdown_output(text: str) -> str:
        """Clean extracted Markdown text (simplified for Docling output)"""
        
        # Remove multiple newlines (e.g., more than 3)
        text = re.sub(r'\n{4,}', '\n\n\n', text)
        
        # Remove leading/trailing whitespace and ensure clean output
        return text.strip()

# NOTE: The old _parse_pdf and _parse_docx methods are removed as _parse_docling replaces them.