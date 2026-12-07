"""Models for context-aware grounded answer generation."""

from typing import Optional

from pydantic import BaseModel, Field

from rag_engine.retrieval.models import MetadataFilter, RetrievalMode


class Citation(BaseModel):
    """A source citation pointing to a specific retrieved chunk."""

    citation_id: int
    doc_id: str
    filename: str
    section_title: str = "Document"
    section_path: list[str] = Field(default_factory=list)
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    excerpt: str


class SupportingDocument(BaseModel):
    """Aggregated reference to a supporting source document."""

    doc_id: str
    filename: str
    file_type: str
    sections: list[str] = Field(default_factory=list)
    pages: list[int] = Field(default_factory=list)


class GenerationRequest(BaseModel):
    """Request payload for context-aware answer generation."""

    query: str = Field(..., min_length=1, description="User question to answer from the knowledge base")
    mode: RetrievalMode = RetrievalMode.HYBRID
    top_k: int = Field(5, ge=1, le=20)
    rerank: bool = True
    filters: Optional[MetadataFilter] = None


class GeneratedAnswer(BaseModel):
    """Structured, grounded answer with citations, instructions, warnings, and references."""

    query: str
    sufficient_evidence: bool
    direct_answer: str
    step_by_step_instructions: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    supporting_documents: list[SupportingDocument] = Field(default_factory=list)
    retrieval_mode: RetrievalMode
    retrieved_chunks_count: int
