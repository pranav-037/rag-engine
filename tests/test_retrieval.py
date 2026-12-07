"""Tests for semantic search, BM25 keyword search, hybrid retrieval, filtering, and reranking."""

from rag_engine.config import Settings
from rag_engine.ingestion import DocumentIngestionPipeline, QdrantVectorStore
from rag_engine.ingestion.models import FileType
from rag_engine.retrieval import (
    MetadataFilter,
    RetrievalMode,
    RetrievalPipeline,
)


class KeywordEmbeddingProvider:
    """Deterministic bag-of-concepts embedding provider for testing semantic similarity."""

    dimension = 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            t = text.lower()
            v = [
                1.0 if any(w in t for w in ("qdrant", "vector", "embedding")) else 0.1,
                1.0 if any(w in t for w in ("ocr", "scanned", "pdf")) else 0.1,
                1.0 if any(w in t for w in ("security", "auth", "mfa")) else 0.1,
                1.0 if any(w in t for w in ("invoice", "billing", "revenue")) else 0.1,
            ]
            norm = sum(x * x for x in v) ** 0.5
            vectors.append([x / norm for x in v])
        return vectors


class OverlapRerankerProvider:
    """Deterministic cross-encoder stub scoring query-document term overlap."""

    def score(self, query: str, documents: list[str]) -> list[float]:
        q_terms = set(query.lower().split())
        scores: list[float] = []
        for doc in documents:
            d_terms = set(doc.lower().split())
            overlap = len(q_terms & d_terms)
            scores.append(float(overlap) / max(len(q_terms), 1))
        return scores


def _build_seeded_pipelines() -> tuple[DocumentIngestionPipeline, RetrievalPipeline]:
    store = QdrantVectorStore(collection_name="retrieval_test", local_path=":memory:")
    embedder = KeywordEmbeddingProvider()
    settings = Settings(chunk_size=300, chunk_overlap=30, min_chunk_size=10)

    ingest = DocumentIngestionPipeline(
        settings=settings,
        embedding_provider=embedder,
        vector_store=store,
    )
    ingest.ingest_bytes(
        content=b"# Vector Storage\nQdrant stores dense embeddings and metadata payloads.",
        filename="architecture.md",
        doc_id="doc_arch",
    )
    ingest.ingest_bytes(
        content=b"# Security Policy\nAll enterprise users must enable MFA authentication.",
        filename="security.txt",
        doc_id="doc_sec",
    )
    ingest.ingest_bytes(
        content=b"# Billing\nQ4 invoice revenue exceeded forecast by 18 percent.",
        filename="finance.md",
        doc_id="doc_fin",
    )

    retrieval = RetrievalPipeline(
        settings=settings,
        embedding_provider=embedder,
        vector_store=store,
        reranker_provider=OverlapRerankerProvider(),
    )
    return ingest, retrieval


def test_semantic_bm25_and_hybrid_retrieval():
    _, retrieval = _build_seeded_pipelines()

    sem_res = retrieval.retrieve(
        query="vector embeddings",
        mode=RetrievalMode.SEMANTIC,
        top_k=2,
        rerank=False,
    )
    assert sem_res.reranked is False
    assert sem_res.results[0].doc_id == "doc_arch"
    assert sem_res.results[0].semantic_score is not None

    bm25_res = retrieval.retrieve(
        query="MFA authentication",
        mode=RetrievalMode.BM25,
        top_k=2,
        rerank=False,
    )
    assert bm25_res.results[0].doc_id == "doc_sec"
    assert bm25_res.results[0].bm25_score is not None

    hybrid_res = retrieval.retrieve(
        query="Qdrant embeddings metadata",
        mode=RetrievalMode.HYBRID,
        top_k=3,
        rerank=True,
    )
    assert hybrid_res.reranked is True
    assert hybrid_res.results[0].doc_id == "doc_arch"
    assert hybrid_res.results[0].rerank_score is not None


def test_metadata_filtering_across_modes():
    _, retrieval = _build_seeded_pipelines()

    txt_only = MetadataFilter(file_types=[FileType.TXT])
    for mode in (RetrievalMode.SEMANTIC, RetrievalMode.BM25, RetrievalMode.HYBRID):
        res = retrieval.retrieve(
            query="enterprise MFA",
            mode=mode,
            top_k=5,
            rerank=False,
            filters=txt_only,
        )
        assert len(res.results) == 1
        assert res.results[0].file_type == "txt"
        assert res.results[0].doc_id == "doc_sec"

    sec_filter = MetadataFilter(section_titles=["Billing"])
    res_billing = retrieval.retrieve(
        query="revenue",
        mode=RetrievalMode.HYBRID,
        top_k=5,
        rerank=True,
        filters=sec_filter,
    )
    assert len(res_billing.results) == 1
    assert res_billing.results[0].section_title == "Billing"
