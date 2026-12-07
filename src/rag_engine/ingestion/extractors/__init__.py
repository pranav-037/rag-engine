"""Document extractors package."""

from rag_engine.ingestion.extractors.base import (
    BaseExtractor,
    ExtractionError,
    UnsupportedFileTypeError,
    detect_file_type,
)
from rag_engine.ingestion.extractors.docx_extractor import DOCXExtractor
from rag_engine.ingestion.extractors.ocr import OCREngine, RapidOCREngine
from rag_engine.ingestion.extractors.pdf_extractor import PDFExtractor
from rag_engine.ingestion.extractors.text_extractor import TextExtractor

__all__ = [
    "BaseExtractor",
    "DOCXExtractor",
    "ExtractionError",
    "OCREngine",
    "PDFExtractor",
    "RapidOCREngine",
    "TextExtractor",
    "UnsupportedFileTypeError",
    "detect_file_type",
]
