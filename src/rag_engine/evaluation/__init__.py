"""RAGAS-style evaluation framework for retrieval and generation quality."""

from rag_engine.evaluation.evaluator import RAGEvaluator
from rag_engine.evaluation.metrics import (
    compute_answer_relevancy,
    compute_citation_accuracy,
    compute_faithfulness,
    cosine_similarity,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from rag_engine.evaluation.models import (
    EvalCase,
    EvalCaseResult,
    EvalReport,
    EvalRequest,
    EvalSummary,
)

__all__ = [
    "EvalCase",
    "EvalCaseResult",
    "EvalReport",
    "EvalRequest",
    "EvalSummary",
    "RAGEvaluator",
    "compute_answer_relevancy",
    "compute_citation_accuracy",
    "compute_faithfulness",
    "cosine_similarity",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
]
