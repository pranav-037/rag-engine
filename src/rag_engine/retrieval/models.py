"""Data models and metadata filter definitions for intelligent retrieval."""

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    Range,
)

from rag_engine.ingestion.models import FileType


class RetrievalMode(str, Enum):
    """Supported retrieval strategies."""

    SEMANTIC = "semantic"
    BM25 = "bm25"
    HYBRID = "hybrid"


class MetadataFilter(BaseModel):
    """Structured metadata filter applied across semantic, BM25, and hybrid search."""

    doc_ids: Optional[list[str]] = None
    filenames: Optional[list[str]] = None
    file_types: Optional[list[FileType]] = None
    section_titles: Optional[list[str]] = None
    ocr_used: Optional[bool] = None
    page_min: Optional[int] = None
    page_max: Optional[int] = None

    def to_qdrant_filter(self) -> Optional[Filter]:
        """Convert this filter into a Qdrant Filter object, or None if empty."""
        conditions: list[FieldCondition] = []

        if self.doc_ids:
            conditions.append(FieldCondition(key="doc_id", match=MatchAny(any=self.doc_ids)))
        if self.filenames:
            conditions.append(FieldCondition(key="filename", match=MatchAny(any=self.filenames)))
        if self.file_types:
            conditions.append(
                FieldCondition(
                    key="file_type",
                    match=MatchAny(any=[ft.value for ft in self.file_types]),
                )
            )
        if self.section_titles:
            conditions.append(
                FieldCondition(key="section_title", match=MatchAny(any=self.section_titles))
            )
        if self.ocr_used is not None:
            conditions.append(
                FieldCondition(key="ocr_used", match=MatchValue(value=self.ocr_used))
            )
        if self.page_min is not None or self.page_max is not None:
            conditions.append(
                FieldCondition(
                    key="page_start",
                    range=Range(gte=self.page_min, lte=self.page_max),
                )
            )

        return Filter(must=conditions) if conditions else None

    def matches(self, payload: dict[str, Any]) -> bool:
        """Evaluate whether a chunk payload satisfies all active filter criteria."""
        if self.doc_ids and payload.get("doc_id") not in self.doc_ids:
            return False
        if self.filenames and payload.get("filename") not in self.filenames:
            return False
        if self.file_types:
            allowed = {ft.value for ft in self.file_types}
            if payload.get("file_type") not in allowed:
                return False
        if self.section_titles and payload.get("section_title") not in self.section_titles:
            return False
        if self.ocr_used is not None and payload.get("ocr_used") != self.ocr_used:
            return False

        page_start = payload.get("page_start")
        if self.page_min is not None:
            if page_start is None or page_start < self.page_min:
                return False
        if self.page_max is not None:
            if page_start is None or page_start > self.page_max:
                return False

        return True


class RetrievedChunk(BaseModel):
    """A retrieved document chunk with provenance and scoring breakdown."""

    chunk_id: str
    doc_id: str
    filename: str
    file_type: str
    text: str
    score: float
    semantic_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rerank_score: Optional[float] = None
    section_title: str = "Document"
    section_path: list[str] = Field(default_factory=list)
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    ocr_used: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_payload(
        cls,
        payload: dict[str, Any],
        score: float,
        semantic_score: Optional[float] = None,
        bm25_score: Optional[float] = None,
        rerank_score: Optional[float] = None,
    ) -> "RetrievedChunk":
        """Construct a RetrievedChunk from a Qdrant or BM25 payload dictionary."""
        known_keys = {
            "chunk_id",
            "doc_id",
            "filename",
            "file_type",
            "text",
            "section_title",
            "section_path",
            "page_start",
            "page_end",
            "ocr_used",
        }
        extra = {k: v for k, v in payload.items() if k not in known_keys}
        return cls(
            chunk_id=str(payload.get("chunk_id", "")),
            doc_id=str(payload.get("doc_id", "")),
            filename=str(payload.get("filename", "")),
            file_type=str(payload.get("file_type", "")),
            text=str(payload.get("text", "")),
            score=score,
            semantic_score=semantic_score,
            bm25_score=bm25_score,
            rerank_score=rerank_score,
            section_title=str(payload.get("section_title", "Document")),
            section_path=list(payload.get("section_path") or []),
            page_start=payload.get("page_start"),
            page_end=payload.get("page_end"),
            ocr_used=bool(payload.get("ocr_used", False)),
            metadata=extra,
        )


class RetrievalStrategyConfig(BaseModel):
    """Per-request or default configurable retrieval strategy options."""

    enable_query_rewriting: Optional[bool] = None
    enable_multi_query: Optional[bool] = None
    max_query_variants: Optional[int] = Field(None, ge=1, le=5)
    enable_metadata_expansion: Optional[bool] = None
    enable_adaptive_top_k: Optional[bool] = None
    adaptive_min_k: Optional[int] = Field(None, ge=1, le=20)
    adaptive_score_drop_ratio: Optional[float] = Field(None, ge=0.0, le=1.0)
    candidate_multiplier: Optional[int] = Field(None, ge=1, le=10)
    rrf_k: Optional[int] = Field(None, ge=1, le=200)


class RetrievalQuery(BaseModel):
    """Request payload for the intelligent retrieval endpoint."""

    query: str = Field(..., min_length=1, description="Natural language or keyword search query")
    mode: RetrievalMode = RetrievalMode.HYBRID
    top_k: int = Field(5, ge=1, le=50)
    rerank: bool = True
    filters: Optional[MetadataFilter] = None
    semantic_weight: Optional[float] = Field(None, ge=0.0, le=1.0)
    keyword_weight: Optional[float] = Field(None, ge=0.0, le=1.0)
    strategy: Optional[RetrievalStrategyConfig] = None


class RetrievalResponse(BaseModel):
    """Response payload containing ranked chunks and execution metadata."""

    query: str
    rewritten_query: Optional[str] = None
    expanded_queries: list[str] = Field(default_factory=list)
    applied_filters: Optional[MetadataFilter] = None
    mode: RetrievalMode
    reranked: bool
    adaptive_k_applied: bool = False
    total_results: int
    results: list[RetrievedChunk]
