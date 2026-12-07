"""Document ingestion pipeline package."""

from rag_engine.ingestion.chunker import SectionAwareChunker
from rag_engine.ingestion.embeddings import EmbeddingProvider, FastEmbedProvider
from rag_engine.ingestion.models import (
    DocumentChunk,
    ExtractedBlock,
    ExtractedDocument,
    FileType,
    IngestionResult,
    Section,
)
from rag_engine.ingestion.normalizer import normalize_document, normalize_text
from rag_engine.ingestion.pipeline import DocumentIngestionPipeline, compute_doc_id
from rag_engine.ingestion.section_parser import parse_sections
from rag_engine.ingestion.vector_store import QdrantVectorStore

__all__ = [
    "DocumentChunk",
    "DocumentIngestionPipeline",
    "EmbeddingProvider",
    "ExtractedBlock",
    "ExtractedDocument",
    "FastEmbedProvider",
    "FileType",
    "IngestionResult",
    "QdrantVectorStore",
    "Section",
    "SectionAwareChunker",
    "compute_doc_id",
    "normalize_document",
    "normalize_text",
    "parse_sections",
]
