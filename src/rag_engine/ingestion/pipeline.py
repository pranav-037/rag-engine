"""End-to-end document ingestion pipeline orchestrator."""

import hashlib
from pathlib import Path
from typing import Any, Optional

from rag_engine.config import Settings, get_settings
from rag_engine.ingestion.chunker import SectionAwareChunker
from rag_engine.ingestion.embeddings import EmbeddingProvider, FastEmbedProvider
from rag_engine.ingestion.extractors import (
    BaseExtractor,
    DOCXExtractor,
    OCREngine,
    PDFExtractor,
    RapidOCREngine,
    TextExtractor,
    detect_file_type,
)
from rag_engine.ingestion.models import FileType, IngestionResult
from rag_engine.ingestion.normalizer import normalize_document
from rag_engine.ingestion.section_parser import parse_sections
from rag_engine.ingestion.vector_store import QdrantVectorStore
from rag_engine.security.models import DocumentAccessPolicy


def compute_doc_id(content: bytes, filename: str) -> str:
    """Compute a deterministic document ID from content hash and filename."""
    digest = hashlib.sha256(content).hexdigest()[:16]
    return f"{Path(filename).stem}_{digest}"


class DocumentIngestionPipeline:
    """Orchestrates extraction, normalization, sectioning, chunking, embedding, and Qdrant upsert."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedding_provider: Optional[EmbeddingProvider] = None,
        vector_store: Optional[QdrantVectorStore] = None,
        ocr_engine: Optional[OCREngine] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.ocr_engine = ocr_engine or RapidOCREngine()
        self.embedding_provider = embedding_provider or FastEmbedProvider(
            model_name=self.settings.embedding_model,
            batch_size=self.settings.embedding_batch_size,
        )
        self.vector_store = vector_store or QdrantVectorStore(
            collection_name=self.settings.qdrant_collection,
            url=self.settings.qdrant_url,
            api_key=self.settings.qdrant_api_key,
            local_path=self.settings.qdrant_local_path,
            private_mode=self.settings.private_mode,
        )
        self.chunker = SectionAwareChunker(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            min_chunk_size=self.settings.min_chunk_size,
        )

    def _get_extractor(self, file_type: FileType, force_ocr: bool = False) -> BaseExtractor:
        if file_type == FileType.PDF:
            return PDFExtractor(
                ocr_enabled=self.settings.ocr_enabled,
                ocr_dpi=self.settings.ocr_dpi,
                ocr_min_text_threshold=self.settings.ocr_min_text_threshold,
                force_ocr=force_ocr,
                ocr_engine=self.ocr_engine,
            )
        if file_type == FileType.DOCX:
            return DOCXExtractor()
        if file_type in (FileType.TXT, FileType.MARKDOWN):
            return TextExtractor(file_type=file_type)
        raise ValueError(f"Unsupported file type: {file_type}")

    def ingest_bytes(
        self,
        content: bytes,
        filename: str,
        doc_id: Optional[str] = None,
        force_ocr: bool = False,
        extra_metadata: Optional[dict[str, Any]] = None,
        access_policy: Optional[DocumentAccessPolicy] = None,
    ) -> IngestionResult:
        """Run the full ingestion pipeline on raw uploaded file bytes."""
        if not content:
            raise ValueError(f"Uploaded file '{filename}' is empty.")

        file_type = detect_file_type(filename)
        resolved_doc_id = doc_id or compute_doc_id(content, filename)

        # 1. Extract raw text & structural hints
        extractor = self._get_extractor(file_type, force_ocr=force_ocr)
        extracted = extractor.extract(content=content, filename=filename, doc_id=resolved_doc_id)
        if extra_metadata:
            extracted.metadata.update(extra_metadata)
        if access_policy is not None:
            extracted.metadata.update(access_policy.to_payload_dict())

        # 2. Clean and normalize text
        normalized = normalize_document(extracted)

        # 3. Identify headings and sections
        sections = parse_sections(normalized)

        # 4. Split content into section-aware chunks
        chunks = self.chunker.chunk(normalized, sections)

        if not chunks:
            return IngestionResult(
                doc_id=resolved_doc_id,
                filename=filename,
                file_type=file_type,
                page_count=extracted.page_count,
                ocr_pages=extracted.ocr_pages,
                sections_detected=len(sections),
                chunks_created=0,
                vectors_stored=0,
                collection=self.vector_store.collection_name,
                status="empty",
            )

        # 5. Generate embeddings
        vectors = self.embedding_provider.embed_documents([c.text for c in chunks])

        # 6. Store embeddings and metadata in Qdrant
        stored = self.vector_store.upsert_chunks(chunks, vectors)

        return IngestionResult(
            doc_id=resolved_doc_id,
            filename=filename,
            file_type=file_type,
            page_count=extracted.page_count,
            ocr_pages=extracted.ocr_pages,
            sections_detected=len(sections),
            chunks_created=len(chunks),
            vectors_stored=stored,
            collection=self.vector_store.collection_name,
            status="success",
        )

    def ingest_file(
        self,
        path: str | Path,
        doc_id: Optional[str] = None,
        force_ocr: bool = False,
    ) -> IngestionResult:
        """Read a file from disk and ingest it."""
        file_path = Path(path)
        content = file_path.read_bytes()
        return self.ingest_bytes(
            content=content,
            filename=file_path.name,
            doc_id=doc_id,
            force_ocr=force_ocr,
        )
