"""Base interface and factory for document extractors."""

from abc import ABC, abstractmethod
from pathlib import Path

from rag_engine.ingestion.models import ExtractedDocument, FileType


class UnsupportedFileTypeError(ValueError):
    """Raised when a file extension is not supported by the ingestion pipeline."""


class ExtractionError(RuntimeError):
    """Raised when text extraction fails for a valid file."""


EXTENSION_MAP: dict[str, FileType] = {
    ".pdf": FileType.PDF,
    ".docx": FileType.DOCX,
    ".txt": FileType.TXT,
    ".md": FileType.MARKDOWN,
    ".markdown": FileType.MARKDOWN,
}


def detect_file_type(filename: str) -> FileType:
    """Determine FileType from a filename's extension."""
    ext = Path(filename).suffix.lower()
    if ext not in EXTENSION_MAP:
        supported = ", ".join(sorted(EXTENSION_MAP))
        raise UnsupportedFileTypeError(
            f"Unsupported file extension '{ext}'. Supported formats: {supported}"
        )
    return EXTENSION_MAP[ext]


class BaseExtractor(ABC):
    """Abstract base class for format-specific document extractors."""

    @abstractmethod
    def extract(self, content: bytes, filename: str, doc_id: str) -> ExtractedDocument:
        """Extract raw text blocks and metadata from document bytes."""
