"""Hybrid retrieval combining semantic search and BM25 via Weighted RRF."""

from typing import Optional

from rag_engine.retrieval.bm25 import BM25Index
from rag_engine.retrieval.models import MetadataFilter, RetrievedChunk
from rag_engine.retrieval.semantic import SemanticRetriever
from rag_engine.security.models import UserPrincipal


class HybridRetriever:
    """Fuses dense semantic and sparse BM25 results using Reciprocal Rank Fusion."""

    def __init__(
        self,
        semantic_retriever: SemanticRetriever,
        bm25_index: BM25Index,
        rrf_k: int = 60,
        semantic_weight: float = 0.6,
        keyword_weight: float = 0.4,
    ) -> None:
        self.semantic_retriever = semantic_retriever
        self.bm25_index = bm25_index
        self.rrf_k = rrf_k
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[MetadataFilter] = None,
        semantic_weight: Optional[float] = None,
        keyword_weight: Optional[float] = None,
        user: Optional[UserPrincipal] = None,
    ) -> list[RetrievedChunk]:
        """Run semantic + BM25 search and fuse rankings with weighted RRF."""
        sem_w = self.semantic_weight if semantic_weight is None else semantic_weight
        kw_w = self.keyword_weight if keyword_weight is None else keyword_weight

        semantic_hits = self.semantic_retriever.search(
            query=query, top_k=top_k, filters=filters, user=user
        )
        bm25_hits = self.bm25_index.search(
            query=query, top_k=top_k, filters=filters, user=user
        )

        fused: dict[str, RetrievedChunk] = {}
        rrf_scores: dict[str, float] = {}

        for rank, chunk in enumerate(semantic_hits, start=1):
            cid = chunk.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + sem_w / (self.rrf_k + rank)
            fused[cid] = chunk

        for rank, chunk in enumerate(bm25_hits, start=1):
            cid = chunk.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + kw_w / (self.rrf_k + rank)
            if cid in fused:
                fused[cid] = fused[cid].model_copy(update={"bm25_score": chunk.bm25_score})
            else:
                fused[cid] = chunk

        ranked = sorted(
            fused.values(),
            key=lambda c: rrf_scores[c.chunk_id],
            reverse=True,
        )
        return [
            chunk.model_copy(update={"score": rrf_scores[chunk.chunk_id]})
            for chunk in ranked[:top_k]
        ]
