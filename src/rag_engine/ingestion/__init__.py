"""Document ingestion pipeline package."""

from rag_engine.ingestion.chunker import SectionAwareChunker
from rag_engine.ingestion.embeddings import (
    EmbeddingProvider,
    FastEmbedProvider,
    OpenAICompatibleEmbeddingProvider,
    build_embedding_provider,
)
from rag_engine.ingestion.models import (
    DocumentChunk,
    ExtractedBlock,
    ExtractedDocument,
    FileType,
    IngestionResult,
    Section,
)
from rag_engine.ingestion.normalizer import normalize_document, normalize_text
from rag_engine.ingestion.pgvector_store import PgVectorStore
from rag_engine.ingestion.pipeline import DocumentIngestionPipeline, compute_doc_id
from rag_engine.ingestion.section_parser import parse_sections
from rag_engine.ingestion.vector_store import QdrantVectorStore, build_vector_store

__all__ = [
    "DocumentChunk",
    "DocumentIngestionPipeline",
    "EmbeddingProvider",
    "ExtractedBlock",
    "ExtractedDocument",
    "FastEmbedProvider",
    "FileType",
    "IngestionResult",
    "OpenAICompatibleEmbeddingProvider",
    "PgVectorStore",
    "QdrantVectorStore",
    "Section",
    "SectionAwareChunker",
    "build_embedding_provider",
    "build_vector_store",
    "compute_doc_id",
    "normalize_document",
    "normalize_text",
    "parse_sections",
]
