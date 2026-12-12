"""RAGAS-style end-to-end RAG evaluation runner."""

import time
from typing import Optional

from rag_engine.admin.tracker import compute_latency_stats
from rag_engine.evaluation.metrics import (
    compute_answer_relevancy,
    compute_citation_accuracy,
    compute_faithfulness,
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
from rag_engine.generation.generator import AnswerGenerator
from rag_engine.retrieval.models import RetrievalMode
from rag_engine.retrieval.pipeline import RetrievalPipeline
from rag_engine.security.models import UserPrincipal


class RAGEvaluator:
    """Runs retrieval and generation benchmarks and aggregates RAGAS/IR metrics."""

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        answer_generator: Optional[AnswerGenerator] = None,
    ) -> None:
        self.retrieval_pipeline = retrieval_pipeline
        self.answer_generator = answer_generator

    def evaluate_case(
        self,
        case: EvalCase,
        k: int = 5,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        rerank: bool = True,
        evaluate_generation: bool = True,
        user: Optional[UserPrincipal] = None,
    ) -> EvalCaseResult:
        """Evaluate a single benchmark case for retrieval and optional generation."""
        t_ret0 = time.perf_counter()
        retrieval = self.retrieval_pipeline.retrieve(
            query=case.query,
            mode=mode,
            top_k=k,
            rerank=rerank,
            filters=case.filters,
            user=user,
        )
        retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0
        chunks = retrieval.results

        if case.relevant_chunk_ids:
            retrieved_ids = [c.chunk_id for c in chunks]
            relevant_ids = set(case.relevant_chunk_ids)
        else:
            retrieved_ids = [c.doc_id for c in chunks]
            relevant_ids = set(case.relevant_doc_ids)

        rec = recall_at_k(retrieved_ids, relevant_ids, k)
        prec = precision_at_k(retrieved_ids, relevant_ids, k)
        mrr = mean_reciprocal_rank(retrieved_ids, relevant_ids, k)
        ndcg = ndcg_at_k(retrieved_ids, relevant_ids, k)

        faithfulness: Optional[float] = None
        relevancy: Optional[float] = None
        citation_acc: Optional[float] = None
        gen_ms: Optional[float] = None
        sufficient: Optional[bool] = None

        if evaluate_generation and self.answer_generator is not None:
            t_gen0 = time.perf_counter()
            answer = self.answer_generator.generate(
                query=case.query,
                mode=mode,
                top_k=k,
                rerank=rerank,
                filters=case.filters,
                user=user,
            )
            gen_ms = round((time.perf_counter() - t_gen0) * 1000.0, 2)
            sufficient = answer.sufficient_evidence

            embedder = self.retrieval_pipeline.embedding_provider
            faithfulness = compute_faithfulness(answer, chunks, embedding_provider=embedder)
            relevancy = compute_answer_relevancy(case.query, answer, embedding_provider=embedder)
            citation_acc = compute_citation_accuracy(
                answer,
                chunks,
                relevant_doc_ids=set(case.relevant_doc_ids) if case.relevant_doc_ids else None,
            )

        total_ms = round(retrieval_ms + (gen_ms or 0.0), 2)
        return EvalCaseResult(
            case_id=case.case_id,
            query=case.query,
            recall_at_k=rec,
            precision_at_k=prec,
            mrr=mrr,
            ndcg_at_k=ndcg,
            faithfulness=faithfulness,
            answer_relevancy=relevancy,
            citation_accuracy=citation_acc,
            retrieval_latency_ms=round(retrieval_ms, 2),
            generation_latency_ms=gen_ms,
            total_latency_ms=total_ms,
            retrieved_doc_ids=[c.doc_id for c in chunks],
            sufficient_evidence=sufficient,
        )

    def evaluate(
        self,
        request: EvalRequest,
        user: Optional[UserPrincipal] = None,
    ) -> EvalReport:
        """Run an EvalRequest across all cases and compute aggregated summary metrics."""
        results = [
            self.evaluate_case(
                case=case,
                k=request.k,
                mode=request.mode,
                rerank=request.rerank,
                evaluate_generation=request.evaluate_generation,
                user=user,
            )
            for case in request.cases
        ]

        n = len(results)
        faith_vals = [r.faithfulness for r in results if r.faithfulness is not None]
        rel_vals = [r.answer_relevancy for r in results if r.answer_relevancy is not None]
        cit_vals = [r.citation_accuracy for r in results if r.citation_accuracy is not None]
        gen_lats = [r.generation_latency_ms for r in results if r.generation_latency_ms is not None]

        summary = EvalSummary(
            total_cases=n,
            k=request.k,
            mode=request.mode,
            mean_recall_at_k=round(sum(r.recall_at_k for r in results) / n, 4),
            mean_precision_at_k=round(sum(r.precision_at_k for r in results) / n, 4),
            mean_mrr=round(sum(r.mrr for r in results) / n, 4),
            mean_ndcg_at_k=round(sum(r.ndcg_at_k for r in results) / n, 4),
            mean_faithfulness=round(sum(faith_vals) / len(faith_vals), 4) if faith_vals else None,
            mean_answer_relevancy=round(sum(rel_vals) / len(rel_vals), 4) if rel_vals else None,
            mean_citation_accuracy=round(sum(cit_vals) / len(cit_vals), 4) if cit_vals else None,
            retrieval_latency=compute_latency_stats([r.retrieval_latency_ms for r in results]),
            generation_latency=compute_latency_stats(gen_lats),
            total_latency=compute_latency_stats([r.total_latency_ms for r in results]),
        )
        return EvalReport(summary=summary, cases=results)
