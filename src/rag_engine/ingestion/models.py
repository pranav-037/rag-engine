"""Domain models for the document ingestion pipeline."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class FileType(str, Enum):
    """Supported document formats."""

    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    MARKDOWN = "markdown"


class ExtractedBlock(BaseModel):
    """A raw structural block extracted from a document."""

    text: str
    page_number: Optional[int] = None
    heading_level: Optional[int] = None
    is_heading: bool = False
    ocr_used: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExtractedDocument(BaseModel):
    """Result of text extraction from a source file."""

    doc_id: str
    filename: str
    file_type: FileType
    blocks: list[ExtractedBlock] = Field(default_factory=list)
    page_count: int = 1
    ocr_pages: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """Join all extracted blocks into a single text string."""
        return "\n\n".join(b.text for b in self.blocks if b.text.strip())


class Section(BaseModel):
    """A logical document section identified by heading hierarchy."""

    title: str
    level: int = 1
    path: list[str] = Field(default_factory=list)
    content: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    ocr_used: bool = False


class DocumentChunk(BaseModel):
    """A normalized, embedded-ready chunk with rich metadata."""

    chunk_id: str
    doc_id: str
    filename: str
    file_type: FileType
    chunk_index: int
    total_chunks: int = 0
    text: str
    section_title: str = "Document"
    section_path: list[str] = Field(default_factory=list)
    heading_level: int = 0
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    char_count: int = 0
    word_count: int = 0
    ocr_used: bool = False
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    extra_metadata: dict[str, Any] = Field(default_factory=dict)

    def to_qdrant_payload(self) -> dict[str, Any]:
        """Serialize chunk text and metadata for Qdrant point payload."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "file_type": self.file_type.value,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "text": self.text,
            "section_title": self.section_title,
            "section_path": self.section_path,
            "heading_level": self.heading_level,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "char_count": self.char_count,
            "word_count": self.word_count,
            "ocr_used": self.ocr_used,
            "ingested_at": self.ingested_at.isoformat(),
            **self.extra_metadata,
        }


class IngestionResult(BaseModel):
    """Summary returned after ingesting a single document."""

    doc_id: str
    filename: str
    file_type: FileType
    page_count: int
    ocr_pages: int
    sections_detected: int
    chunks_created: int
    vectors_stored: int
    collection: str
    status: str = "success"
