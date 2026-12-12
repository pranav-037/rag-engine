"""Tests for RAGAS-style evaluation metrics, RAGEvaluator, and /api/v1/evaluate."""

import json

from rag_engine.api import run_evaluation
from rag_engine.config import Settings
from rag_engine.evaluation import (
    EvalCase,
    EvalRequest,
    RAGEvaluator,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from rag_engine.generation import AnswerGenerator
from rag_engine.ingestion import DocumentIngestionPipeline, QdrantVectorStore
from rag_engine.retrieval import RetrievalMode, RetrievalPipeline
from rag_engine.security import AuditLogger, Role, UserPrincipal


class _EvalEmbedder:
    dimension = 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            t = text.lower()
            v = [
                1.0 if any(w in t for w in ("pto", "vacation", "leave", "days")) else 0.1,
                1.0 if any(w in t for w in ("key", "rotate", "vault")) else 0.1,
                1.0 if any(w in t for w in ("founded", "austin", "2021")) else 0.1,
                0.2,
            ]
            norm = sum(x * x for x in v) ** 0.5
            vectors.append([x / norm for x in v])
        return vectors


class _EvalReranker:
    def score(self, query: str, documents: list[str]) -> list[float]:
        q = set(query.lower().split())
        return [float(len(q & set(d.lower().split()))) / max(len(q), 1) for d in documents]


class _EvalLLM:
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if "pto" in user_prompt.lower() or "vacation" in user_prompt.lower():
            return json.dumps(
                {
                    "sufficient_evidence": True,
                    "direct_answer": "Full-time employees receive 22 days of PTO per year [1].",
                    "step_by_step_instructions": ["Accrue 1.83 days monthly."],
                    "cited_source_ids": [1],
                    "warnings": [],
                }
            )
        return json.dumps(
            {
                "sufficient_evidence": True,
                "direct_answer": "Rotate API keys every 90 days in Vault [1].",
                "step_by_step_instructions": ["Generate a new key in Vault."],
                "cited_source_ids": [1],
                "warnings": ["Revoking old keys immediately causes downtime."],
            }
        )


def test_ir_metrics():
    retrieved = ["d2", "d1", "d3", "d1"]
    relevant = {"d1", "d4"}

    assert recall_at_k(retrieved, relevant, k=3) == 0.5
    assert precision_at_k(retrieved, relevant, k=4) == 0.5
    assert mean_reciprocal_rank(retrieved, relevant, k=4) == 0.5
    assert 0.0 < ndcg_at_k(retrieved, relevant, k=4) < 1.0
    assert ndcg_at_k(["d1", "d4"], relevant, k=2) == 1.0


def test_end_to_end_rag_evaluator_and_api():
    store = QdrantVectorStore(collection_name="eval_test", local_path=":memory:")
    embedder = _EvalEmbedder()
    settings = Settings(chunk_size=300, chunk_overlap=30, min_chunk_size=10, private_mode=True)

    ingest = DocumentIngestionPipeline(
        settings=settings,
        embedding_provider=embedder,
        vector_store=store,
    )
    ingest.ingest_bytes(
        content=b"# PTO Policy\nFull-time employees receive 22 days of PTO per year, accrued at 1.83 days monthly.",
        filename="handbook.md",
        doc_id="doc_pto",
    )
    ingest.ingest_bytes(
        content=b"# Key Rotation\nRotate API keys every 90 days in Vault. Revoking old keys immediately causes downtime.",
        filename="security.md",
        doc_id="doc_keys",
    )

    retrieval = RetrievalPipeline(
        settings=settings,
        embedding_provider=embedder,
        vector_store=store,
        reranker_provider=_EvalReranker(),
    )
    generator = AnswerGenerator(
        retrieval_pipeline=retrieval,
        llm_provider=_EvalLLM(),
        settings=settings,
    )
    evaluator = RAGEvaluator(retrieval_pipeline=retrieval, answer_generator=generator)

    req = EvalRequest(
        cases=[
            EvalCase(
                case_id="c1",
                query="How many PTO days do employees receive?",
                relevant_doc_ids=["doc_pto"],
            ),
            EvalCase(
                case_id="c2",
                query="How often should we rotate API keys?",
                relevant_doc_ids=["doc_keys"],
            ),
        ],
        k=2,
        mode=RetrievalMode.HYBRID,
        rerank=True,
        evaluate_generation=True,
    )

    admin = UserPrincipal(user_id="u_admin", username="admin", role=Role.ADMIN)
    audit = AuditLogger(log_path=None)
    report = run_evaluation(request=req, user=admin, evaluator=evaluator, audit=audit)

    assert report.summary.total_cases == 2
    assert report.summary.mean_recall_at_k == 1.0
    assert report.summary.mean_mrr == 1.0
    assert report.summary.mean_ndcg_at_k == 1.0
    assert report.summary.mean_faithfulness is not None and report.summary.mean_faithfulness > 0.5
    assert report.summary.mean_answer_relevancy is not None and report.summary.mean_answer_relevancy > 0.5
    assert report.summary.mean_citation_accuracy == 1.0
    assert report.summary.retrieval_latency.count == 2
    assert report.summary.generation_latency.count == 2
    assert report.summary.total_latency.p95_ms >= report.summary.total_latency.p50_ms
