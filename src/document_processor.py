"""Document processing module for PDF extraction and text chunking."""

import json
import os
import tempfile
from typing import List, Dict, Tuple
LOG_PATH = r"c:\Users\Lanke\Documents\Projects\research-rag-agent\.cursor\debug.log"

def debug_log(location, message, data=None, hypothesis_id=None):
    """Write debug log entry."""
    try:
        entry = {
            "location": location,
            "message": message,
            "data": data or {},
            "timestamp": __import__("time").time() * 1000,
            "sessionId": "debug-session",
            "runId": "run1",
            "hypothesisId": hypothesis_id
        }
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass

# #region agent log
debug_log("document_processor.py:10", "Starting imports", {"step": "start"}, "D")
# #endregion

from pypdf import PdfReader

# #region agent log
debug_log("document_processor.py:15", "pypdf imported", {"step": "pypdf_imported"}, "D")
# #endregion

# #region agent log
debug_log("document_processor.py:18", "Before text splitter import", {"step": "before_text_splitters"}, "A")
# #endregion

# Try langchain.text_splitter first (doesn't pull in transformers), fallback to simple implementation
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    # #region agent log
    debug_log("document_processor.py:23", "langchain.text_splitter imported successfully", {"step": "text_splitters_imported", "source": "langchain"}, "A")
    # #endregion
except ImportError:
    # Fallback: Simple text splitter implementation (avoids transformers/torch dependency)
    # #region agent log
    debug_log("document_processor.py:27", "langchain.text_splitter not available, using simple splitter", {"step": "fallback_splitter"}, "A")
    # #endregion
    
    class RecursiveCharacterTextSplitter:
        """Simple text splitter that avoids transformers dependency."""
        def __init__(self, chunk_size=1000, chunk_overlap=200, length_function=len, **kwargs):
            self.chunk_size = chunk_size
            self.chunk_overlap = chunk_overlap
            self.length_function = length_function
        
        def split_text(self, text: str) -> List[str]:
            """Split text into chunks."""
            if self.length_function(text) <= self.chunk_size:
                return [text]
            
            chunks = []
            separators = ["\n\n", "\n", ". ", " ", ""]
            
            start = 0
            while start < len(text):
                end = min(start + self.chunk_size, len(text))
                chunk = text[start:end]
                
                # Try to split at a separator
                if end < len(text):
                    for sep in separators:
                        if sep and sep in chunk:
                            # Find last occurrence of separator
                            last_sep = chunk.rfind(sep)
                            if last_sep > 0:
                                chunk = chunk[:last_sep + len(sep)]
                                end = start + len(chunk)
                                break
                
                chunks.append(chunk.strip())
                start = end - self.chunk_overlap
                if start < 0:
                    start = end
            
            return chunks

# #region agent log
debug_log("document_processor.py:65", "Before langchain_core import", {"step": "before_langchain_core"}, "D")
# #endregion

from langchain_core.documents import Document

# #region agent log
debug_log("document_processor.py:68", "All imports successful", {"step": "all_imports_done"}, "D")
# #endregion


def extract_text_from_pdf(pdf_path: str) -> List[Tuple[str, int]]:
    """
    Extract text from a PDF file with page number tracking.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        List of tuples containing (text, page_number) for each page
    """
    try:
        reader = PdfReader(pdf_path)
        pages = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            pages.append((text, page_num))
        return pages
    except Exception as e:
        raise Exception(f"Error extracting text from PDF {pdf_path}: {str(e)}")


def process_pdf_file(pdf_file, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
    """
    Process a PDF file uploaded via Streamlit file uploader.
    
    Args:
        pdf_file: Streamlit UploadedFile object
        chunk_size: Size of text chunks (default: 1000)
        chunk_overlap: Overlap between chunks (default: 200)
        
    Returns:
        List of Document objects with metadata including page numbers
    """
    # Save uploaded file temporarily (cross-platform compatible)
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
        tmp_path = tmp_file.name
        tmp_file.write(pdf_file.getbuffer())
    
    try:
        # Extract text with page numbers
        pages = extract_text_from_pdf(tmp_path)
        
        # Combine all pages into a single text with page markers
        # We'll track which page each chunk comes from
        full_text = ""
        page_boundaries = []  # Track character positions for page boundaries
        char_pos = 0
        
        for page_text, page_num in pages:
            page_boundaries.append((char_pos, char_pos + len(page_text), page_num))
            full_text += page_text + "\n"
            char_pos += len(page_text) + 1  # +1 for newline
        
        # Create text splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        
        # Split text into chunks
        chunks = text_splitter.split_text(full_text)
        
        # Determine page number for each chunk
        documents = []
        chunk_start = 0
        
        for i, chunk in enumerate(chunks):
            # Find which page this chunk belongs to
            chunk_end = chunk_start + len(chunk)
            chunk_mid = (chunk_start + chunk_end) // 2
            
            # Find the page that contains the middle of this chunk
            page_number = 1
            for start_pos, end_pos, page_num in page_boundaries:
                if start_pos <= chunk_mid < end_pos:
                    page_number = page_num
                    break
            
            doc = Document(
                page_content=chunk,
                metadata={
                    "filename": pdf_file.name,
                    "chunk_index": i,
                    "source": pdf_file.name,
                    "page_number": page_number,
                }
            )
            documents.append(doc)
            
            # Update chunk_start for next iteration (accounting for overlap)
            if i < len(chunks) - 1:
                chunk_start = chunk_end - chunk_overlap
        
        return documents
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def process_multiple_pdfs(pdf_files: List, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
    """
    Process multiple PDF files.
    
    Args:
        pdf_files: List of Streamlit UploadedFile objects
        chunk_size: Size of text chunks (default: 1000)
        chunk_overlap: Overlap between chunks (default: 200)
        
    Returns:
        List of Document objects from all files
    """
    all_documents = []
    for pdf_file in pdf_files:
        documents = process_pdf_file(pdf_file, chunk_size, chunk_overlap)
        all_documents.extend(documents)
    return all_documents

