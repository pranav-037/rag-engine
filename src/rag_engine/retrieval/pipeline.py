"""Unified intelligent retrieval pipeline."""

from typing import Optional

from rag_engine.config import Settings, get_settings
from rag_engine.ingestion.embeddings import EmbeddingProvider, FastEmbedProvider
from rag_engine.ingestion.vector_store import QdrantVectorStore
from rag_engine.retrieval.bm25 import BM25Index
from rag_engine.retrieval.hybrid import HybridRetriever
from rag_engine.retrieval.models import (
    MetadataFilter,
    RetrievalMode,
    RetrievalQuery,
    RetrievalResponse,
    RetrievedChunk,
)
from rag_engine.retrieval.reranker import CrossEncoderReranker, RerankerProvider
from rag_engine.retrieval.semantic import SemanticRetriever
from rag_engine.security.models import UserPrincipal


class RetrievalPipeline:
    """Orchestrates semantic, BM25, and hybrid retrieval with metadata filtering and reranking."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedding_provider: Optional[EmbeddingProvider] = None,
        vector_store: Optional[QdrantVectorStore] = None,
        bm25_index: Optional[BM25Index] = None,
        reranker_provider: Optional[RerankerProvider] = None,
    ) -> None:
        self.settings = settings or get_settings()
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
        self.bm25_index = bm25_index if bm25_index is not None else BM25Index()
        self.semantic_retriever = SemanticRetriever(
            embedding_provider=self.embedding_provider,
            vector_store=self.vector_store,
        )
        self.hybrid_retriever = HybridRetriever(
            semantic_retriever=self.semantic_retriever,
            bm25_index=self.bm25_index,
            rrf_k=self.settings.hybrid_rrf_k,
            semantic_weight=self.settings.hybrid_semantic_weight,
            keyword_weight=self.settings.hybrid_keyword_weight,
        )
        self.reranker = CrossEncoderReranker(
            provider=reranker_provider,
            model_name=self.settings.reranker_model,
        )

    def sync_bm25(self) -> int:
        """Synchronize the BM25 index from all payloads in Qdrant."""
        return self.bm25_index.sync_from_vector_store(self.vector_store)

    def _ensure_bm25_hydrated(self) -> None:
        if self.bm25_index.size == 0:
            stats = self.vector_store.collection_stats()
            if stats.get("points_count", 0) > 0:
                self.sync_bm25()

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: Optional[int] = None,
        rerank: bool = True,
        filters: Optional[MetadataFilter] = None,
        semantic_weight: Optional[float] = None,
        keyword_weight: Optional[float] = None,
        user: Optional[UserPrincipal] = None,
    ) -> RetrievalResponse:
        """Execute retrieval according to mode, filters, ACLs, and optional reranking."""
        resolved_top_k = top_k or self.settings.retrieval_default_top_k
        candidate_k = (
            resolved_top_k * self.settings.retrieval_candidate_multiplier
            if rerank
            else resolved_top_k
        )

        if mode in (RetrievalMode.BM25, RetrievalMode.HYBRID):
            self._ensure_bm25_hydrated()

        candidates: list[RetrievedChunk]
        if mode == RetrievalMode.SEMANTIC:
            candidates = self.semantic_retriever.search(
                query=query,
                top_k=candidate_k,
                filters=filters,
                user=user,
            )
        elif mode == RetrievalMode.BM25:
            candidates = self.bm25_index.search(
                query=query,
                top_k=candidate_k,
                filters=filters,
                user=user,
            )
        else:
            candidates = self.hybrid_retriever.search(
                query=query,
                top_k=candidate_k,
                filters=filters,
                semantic_weight=semantic_weight,
                keyword_weight=keyword_weight,
                user=user,
            )

        if rerank and candidates:
            results = self.reranker.rerank(query=query, candidates=candidates, top_k=resolved_top_k)
            reranked = True
        else:
            results = candidates[:resolved_top_k]
            reranked = False

        return RetrievalResponse(
            query=query,
            mode=mode,
            reranked=reranked,
            total_results=len(results),
            results=results,
        )

    def query(
        self,
        request: RetrievalQuery,
        user: Optional[UserPrincipal] = None,
    ) -> RetrievalResponse:
        """Execute a RetrievalQuery model."""
        return self.retrieve(
            query=request.query,
            mode=request.mode,
            top_k=request.top_k,
            rerank=request.rerank,
            filters=request.filters,
            semantic_weight=request.semantic_weight,
            keyword_weight=request.keyword_weight,
            user=user,
        )
