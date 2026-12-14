"""Unified intelligent retrieval pipeline with rewriting, multi-query, expansion, and adaptive top-K."""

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
    RetrievalStrategyConfig,
    RetrievedChunk,
)
from rag_engine.retrieval.query_rewriter import (
    QueryRewriter,
    extract_metadata_hints,
    generate_multi_queries,
)
from rag_engine.retrieval.reranker import CrossEncoderReranker, RerankerProvider
from rag_engine.retrieval.semantic import SemanticRetriever
from rag_engine.security.models import UserPrincipal


def select_adaptive_top_k(
    results: list[RetrievedChunk],
    min_k: int = 1,
    max_k: int = 5,
    score_drop_ratio: float = 0.5,
) -> list[RetrievedChunk]:
    """Dynamically trim ranked results between min_k and max_k on sharp relevance drop-offs."""
    if not results:
        return []
    bounded = results[:max_k]
    if len(bounded) <= min_k:
        return bounded

    top_score = bounded[0].score
    selected = bounded[:min_k]

    if top_score > 0:
        cutoff = top_score * score_drop_ratio
        for chunk in bounded[min_k:]:
            if chunk.score < cutoff:
                break
            selected.append(chunk)
        return selected

    # For negative cross-encoder logits, use relative spread from top to bottom candidate
    bottom_score = bounded[-1].score
    spread = top_score - bottom_score
    if spread <= 0:
        return bounded
    max_drop = spread * (1.0 - score_drop_ratio)
    for chunk in bounded[min_k:]:
        if (top_score - chunk.score) > max_drop:
            break
        selected.append(chunk)
    return selected


def _fuse_multi_query_results(
    result_lists: list[list[RetrievedChunk]],
    rrf_k: int,
    limit: int,
) -> list[RetrievedChunk]:
    """Fuse ranked chunk lists from multiple query variants using Reciprocal Rank Fusion."""
    if len(result_lists) == 1:
        return result_lists[0][:limit]

    fused: dict[str, RetrievedChunk] = {}
    rrf_scores: dict[str, float] = {}

    for chunks in result_lists:
        for rank, chunk in enumerate(chunks, start=1):
            cid = chunk.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            if cid not in fused:
                fused[cid] = chunk
            else:
                existing = fused[cid]
                updates: dict[str, float] = {}
                if existing.semantic_score is None and chunk.semantic_score is not None:
                    updates["semantic_score"] = chunk.semantic_score
                if existing.bm25_score is None and chunk.bm25_score is not None:
                    updates["bm25_score"] = chunk.bm25_score
                if updates:
                    fused[cid] = existing.model_copy(update=updates)

    ordered = sorted(fused.values(), key=lambda c: rrf_scores[c.chunk_id], reverse=True)
    return [c.model_copy(update={"score": rrf_scores[c.chunk_id]}) for c in ordered[:limit]]


class RetrievalPipeline:
    """Orchestrates query rewriting, multi-query, metadata expansion, retrieval, reranking, and adaptive top-K."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedding_provider: Optional[EmbeddingProvider] = None,
        vector_store: Optional[QdrantVectorStore] = None,
        bm25_index: Optional[BM25Index] = None,
        reranker_provider: Optional[RerankerProvider] = None,
        query_rewriter: Optional[QueryRewriter] = None,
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
        self.query_rewriter = query_rewriter or QueryRewriter()

    def sync_bm25(self) -> int:
        """Synchronize the BM25 index from all payloads in Qdrant."""
        return self.bm25_index.sync_from_vector_store(self.vector_store)

    def _ensure_bm25_hydrated(self) -> None:
        if self.bm25_index.size == 0:
            stats = self.vector_store.collection_stats()
            if stats.get("points_count", 0) > 0:
                self.sync_bm25()

    def _search_single(
        self,
        query: str,
        mode: RetrievalMode,
        candidate_k: int,
        filters: Optional[MetadataFilter],
        semantic_weight: Optional[float],
        keyword_weight: Optional[float],
        user: Optional[UserPrincipal],
    ) -> list[RetrievedChunk]:
        if mode == RetrievalMode.SEMANTIC:
            return self.semantic_retriever.search(
                query=query,
                top_k=candidate_k,
                filters=filters,
                user=user,
            )
        if mode == RetrievalMode.BM25:
            return self.bm25_index.search(
                query=query,
                top_k=candidate_k,
                filters=filters,
                user=user,
            )
        return self.hybrid_retriever.search(
            query=query,
            top_k=candidate_k,
            filters=filters,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
            user=user,
        )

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
        strategy: Optional[RetrievalStrategyConfig] = None,
    ) -> RetrievalResponse:
        """Execute configurable retrieval with optional rewriting, multi-query, expansion, and adaptive top-K."""
        strat = strategy or RetrievalStrategyConfig()
        use_rewrite = (
            strat.enable_query_rewriting
            if strat.enable_query_rewriting is not None
            else self.settings.retrieval_enable_query_rewriting
        )
        use_multi = (
            strat.enable_multi_query
            if strat.enable_multi_query is not None
            else self.settings.retrieval_enable_multi_query
        )
        max_variants = strat.max_query_variants or self.settings.retrieval_max_query_variants
        use_meta_exp = (
            strat.enable_metadata_expansion
            if strat.enable_metadata_expansion is not None
            else self.settings.retrieval_enable_metadata_expansion
        )
        use_adaptive = (
            strat.enable_adaptive_top_k
            if strat.enable_adaptive_top_k is not None
            else self.settings.retrieval_enable_adaptive_top_k
        )
        min_k = strat.adaptive_min_k or self.settings.retrieval_adaptive_min_k
        drop_ratio = (
            strat.adaptive_score_drop_ratio
            if strat.adaptive_score_drop_ratio is not None
            else self.settings.retrieval_adaptive_score_drop_ratio
        )
        multiplier = strat.candidate_multiplier or self.settings.retrieval_candidate_multiplier
        rrf_k = strat.rrf_k or self.settings.hybrid_rrf_k

        resolved_top_k = top_k or self.settings.retrieval_default_top_k
        candidate_k = resolved_top_k * multiplier if rerank else resolved_top_k

        if mode in (RetrievalMode.BM25, RetrievalMode.HYBRID):
            self._ensure_bm25_hydrated()

        rewritten = self.query_rewriter.rewrite(query) if use_rewrite else query.strip()

        if use_meta_exp:
            effective_filters, expansion_terms = extract_metadata_hints(rewritten, filters)
        else:
            effective_filters, expansion_terms = filters, []

        if use_multi:
            queries = generate_multi_queries(
                rewritten,
                max_queries=max_variants,
                expansion_terms=expansion_terms,
            )
        else:
            queries = [rewritten]

        result_lists = [
            self._search_single(
                query=q_var,
                mode=mode,
                candidate_k=candidate_k,
                filters=effective_filters,
                semantic_weight=semantic_weight,
                keyword_weight=keyword_weight,
                user=user,
            )
            for q_var in queries
        ]
        candidates = _fuse_multi_query_results(result_lists, rrf_k=rrf_k, limit=candidate_k)

        if rerank and candidates:
            ranked = self.reranker.rerank(query=rewritten, candidates=candidates, top_k=resolved_top_k)
            reranked = True
        else:
            ranked = candidates[:resolved_top_k]
            reranked = False

        if use_adaptive and ranked:
            results = select_adaptive_top_k(
                ranked,
                min_k=min(min_k, resolved_top_k),
                max_k=resolved_top_k,
                score_drop_ratio=drop_ratio,
            )
        else:
            results = ranked

        return RetrievalResponse(
            query=query,
            rewritten_query=rewritten,
            expanded_queries=queries,
            applied_filters=effective_filters,
            mode=mode,
            reranked=reranked,
            adaptive_k_applied=use_adaptive,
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
            strategy=request.strategy,
        )
