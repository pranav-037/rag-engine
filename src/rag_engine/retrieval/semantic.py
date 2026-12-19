"""Semantic dense vector retrieval backed by Qdrant."""

from typing import Optional

from qdrant_client.models import Filter

from rag_engine.ingestion.embeddings import EmbeddingProvider
from rag_engine.ingestion.vector_store import QdrantVectorStore
from rag_engine.retrieval.models import MetadataFilter, RetrievedChunk
from rag_engine.security.models import UserPrincipal
from rag_engine.security.permissions import build_access_qdrant_filter, can_access_payload


def _merge_qdrant_filters(
    meta_filter: Optional[Filter],
    access_filter: Optional[Filter],
) -> Optional[Filter]:
    if meta_filter and access_filter:
        return Filter(must=[meta_filter, access_filter])
    return meta_filter or access_filter


class SemanticRetriever:
    """Embeds queries and performs cosine similarity search in Qdrant."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: QdrantVectorStore,
    ) -> None:
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[MetadataFilter] = None,
        user: Optional[UserPrincipal] = None,
    ) -> list[RetrievedChunk]:
        """Run dense vector search with optional metadata and document-level ACL filtering."""
        if not query.strip():
            return []

        if hasattr(self.embedding_provider, "embed_query"):
            query_vector = self.embedding_provider.embed_query(query)
        else:
            query_vector = self.embedding_provider.embed_documents([query])[0]
        meta_qdrant = filters.to_qdrant_filter() if filters else None
        access_qdrant = build_access_qdrant_filter(user) if user else None
        combined_filter = _merge_qdrant_filters(meta_qdrant, access_qdrant)

        hits = self.vector_store.search(
            query_vector=query_vector,
            limit=top_k,
            query_filter=combined_filter,
            filters=filters,
            user=user,
        )

        results: list[RetrievedChunk] = []
        for payload, score in hits:
            if user and not can_access_payload(user, payload):
                continue
            results.append(
                RetrievedChunk.from_payload(
                    payload=payload,
                    score=score,
                    semantic_score=score,
                )
            )
        return results
