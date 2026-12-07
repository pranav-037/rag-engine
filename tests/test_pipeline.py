"""End-to-end tests for DocumentIngestionPipeline with in-memory Qdrant."""

import hashlib

from rag_engine.config import Settings
from rag_engine.ingestion import DocumentIngestionPipeline, QdrantVectorStore


class FakeEmbeddingProvider:
    """Fast deterministic embedding provider for offline pipeline tests."""

    dimension = 8

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vectors.append([digest[i] / 255.0 for i in range(self.dimension)])
        return vectors


def test_pipeline_ingests_markdown_and_stores_metadata_in_qdrant():
    store = QdrantVectorStore(collection_name="test_docs", local_path=":memory:")
    pipeline = DocumentIngestionPipeline(
        settings=Settings(chunk_size=200, chunk_overlap=30, min_chunk_size=10),
        embedding_provider=FakeEmbeddingProvider(),
        vector_store=store,
    )

    content = (
        "# System Architecture\n"
        "The ingestion pipeline extracts, cleans, and chunks enterprise documents.\n\n"
        "## Vector Storage\n"
        "All chunk embeddings and section metadata are stored in Qdrant."
    ).encode("utf-8")

    result = pipeline.ingest_bytes(content=content, filename="architecture.md")
    assert result.status == "success"
    assert result.sections_detected == 2
    assert result.chunks_created == 2
    assert result.vectors_stored == 2

    stats = store.collection_stats()
    assert stats["exists"] is True
    assert stats["points_count"] == 2

    # Verify re-ingesting same document replaces existing chunks cleanly
    result2 = pipeline.ingest_bytes(content=content, filename="architecture.md")
    assert result2.vectors_stored == 2
    assert store.collection_stats()["points_count"] == 2

    # Verify deletion
    store.delete_document(result.doc_id)
    assert store.collection_stats()["points_count"] == 0
