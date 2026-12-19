"""Qdrant vector store client for storing document chunk embeddings and metadata."""

from pathlib import Path
from typing import Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from rag_engine.ingestion.models import DocumentChunk
from rag_engine.security.private_mode import validate_private_endpoint


class QdrantVectorStore:
    """Manages Qdrant collection setup, payload indexing, and chunk upserts."""

    def __init__(
        self,
        collection_name: str = "enterprise_documents",
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        local_path: Optional[str] = "./data/qdrant",
        client: Optional[QdrantClient] = None,
        private_mode: bool = False,
    ) -> None:
        validate_private_endpoint(url, private_mode=private_mode, service_name="Qdrant")
        self.collection_name = collection_name
        if client is not None:
            self.client = client
        elif url:
            self.client = QdrantClient(url=url, api_key=api_key)
        elif local_path == ":memory:":
            self.client = QdrantClient(":memory:")
        else:
            path = Path(local_path or "./data/qdrant")
            path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path))

    def ensure_collection(self, vector_size: int) -> None:
        """Create the Qdrant collection and metadata payload indexes if missing."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            for field_name in ("doc_id", "file_type", "section_title"):
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field_name,
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                except Exception:
                    # In-memory Qdrant may not require explicit payload indexes
                    pass

    def delete_document(self, doc_id: str) -> None:
        """Remove all stored chunks belonging to doc_id."""
        if not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
                )
            ),
        )

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
        replace_existing: bool = True,
    ) -> int:
        """Store chunk vectors and payloads in Qdrant."""
        if not chunks:
            return 0
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")

        self.ensure_collection(vector_size=len(vectors[0]))

        if replace_existing:
            doc_ids = {chunk.doc_id for chunk in chunks}
            for doc_id in doc_ids:
                self.delete_document(doc_id)

        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload=chunk.to_qdrant_payload(),
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search(
        self,
        query_vector: list[float],
        limit: int = 10,
        query_filter: Optional[Filter] = None,
        filters: Optional[Any] = None,
        user: Optional[Any] = None,
    ) -> list[tuple[dict[str, Any], float]]:
        """Query Qdrant for the most similar vectors, returning (payload, score) pairs."""
        del filters, user  # Qdrant uses pre-built query_filter
        if not self.client.collection_exists(self.collection_name):
            return []
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return [(dict(point.payload or {}), float(point.score)) for point in response.points]

    def scroll_all_payloads(self, batch_size: int = 256) -> list[dict[str, Any]]:
        """Retrieve all stored payloads from the collection for BM25 index hydration."""
        if not self.client.collection_exists(self.collection_name):
            return []
        payloads: list[dict[str, Any]] = []
        offset = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                if point.payload:
                    payloads.append(dict(point.payload))
            if next_offset is None:
                break
            offset = next_offset
        return payloads

    def get_document_payloads(self, doc_id: str) -> list[dict[str, Any]]:
        """Return stored payloads for a specific doc_id."""
        if not self.client.collection_exists(self.collection_name):
            return []
        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
            limit=100,
            with_payload=True,
            with_vectors=False,
        )
        return [dict(p.payload) for p in points if p.payload]

    def update_document_payload(self, doc_id: str, payload_updates: dict[str, Any]) -> None:
        """Update metadata/ACL payload fields on all chunks belonging to doc_id."""
        if not self.client.collection_exists(self.collection_name):
            return
        self.client.set_payload(
            collection_name=self.collection_name,
            payload=payload_updates,
            points=FilterSelector(
                filter=Filter(
                    must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
                )
            ),
        )

    def collection_stats(self) -> dict[str, Any]:
        """Return basic collection statistics."""
        if not self.client.collection_exists(self.collection_name):
            return {
                "collection": self.collection_name,
                "exists": False,
                "points_count": 0,
            }
        info = self.client.get_collection(self.collection_name)
        return {
            "collection": self.collection_name,
            "exists": True,
            "points_count": info.points_count or 0,
            "status": str(info.status),
        }


def build_vector_store(settings: Any):
    """Construct the configured vector store backend (qdrant or pgvector)."""
    backend = settings.vector_store_backend.strip().lower()
    use_pgvector = backend == "pgvector" or (backend == "auto" and bool(settings.database_url))
    if use_pgvector:
        from rag_engine.ingestion.pgvector_store import PgVectorStore

        return PgVectorStore(
            database_url=settings.database_url or "",
            table_name=settings.pgvector_table,
            private_mode=settings.private_mode,
        )
    return QdrantVectorStore(
        collection_name=settings.qdrant_collection,
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        local_path=settings.qdrant_local_path,
        private_mode=settings.private_mode,
    )
