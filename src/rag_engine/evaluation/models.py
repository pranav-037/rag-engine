"""Data models for RAGAS-style retrieval and generation evaluation."""

from typing import Optional

from pydantic import BaseModel, Field

from rag_engine.admin.models import LatencyStats
from rag_engine.retrieval.models import MetadataFilter, RetrievalMode


class EvalCase(BaseModel):
    """A single evaluation benchmark case with ground-truth references."""

    case_id: str
    query: str
    relevant_doc_ids: list[str] = Field(default_factory=list)
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    reference_answer: Optional[str] = None
    filters: Optional[MetadataFilter] = None


class EvalRequest(BaseModel):
    """Request payload for running an evaluation suite."""

    cases: list[EvalCase] = Field(..., min_length=1)
    k: int = Field(5, ge=1, le=50)
    mode: RetrievalMode = RetrievalMode.HYBRID
    rerank: bool = True
    evaluate_generation: bool = True


class EvalCaseResult(BaseModel):
    """Detailed evaluation metrics for a single test case."""

    case_id: str
    query: str
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    citation_accuracy: Optional[float] = None
    retrieval_latency_ms: float
    generation_latency_ms: Optional[float] = None
    total_latency_ms: float
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    sufficient_evidence: Optional[bool] = None


class EvalSummary(BaseModel):
    """Aggregated RAGAS-style metrics across all evaluation cases."""

    total_cases: int
    k: int
    mode: RetrievalMode
    mean_recall_at_k: float
    mean_precision_at_k: float
    mean_mrr: float
    mean_ndcg_at_k: float
    mean_faithfulness: Optional[float] = None
    mean_answer_relevancy: Optional[float] = None
    mean_citation_accuracy: Optional[float] = None
    retrieval_latency: LatencyStats
    generation_latency: LatencyStats
    total_latency: LatencyStats


class EvalReport(BaseModel):
    """Complete evaluation report with summary and per-case results."""

    summary: EvalSummary
    cases: list[EvalCaseResult]
