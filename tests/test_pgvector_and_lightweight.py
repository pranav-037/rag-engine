"""Unit tests for PgVectorStore, backend factory, API embeddings, and reranker toggle."""

import pytest

from rag_engine.config import Settings
from rag_engine.ingestion import (
    DocumentChunk,
    FileType,
    OpenAICompatibleEmbeddingProvider,
    PgVectorStore,
    QdrantVectorStore,
    build_embedding_provider,
    build_vector_store,
)
from rag_engine.ingestion.pgvector_store import build_pg_where_clause
from rag_engine.retrieval import MetadataFilter, RetrievalMode, RetrievalPipeline
from rag_engine.security import ExternalTransmissionBlockedError, Role, UserPrincipal


class _FakeCursor:
    def __init__(self, log: list[tuple[str, object]], rows=None) -> None:
        self._log = log
        self._rows = rows or []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, sql: str, params=None) -> None:
        self._log.append((sql.strip(), params))

    def executemany(self, sql: str, rows) -> None:
        self._log.append((sql.strip(), list(rows)))

    def fetchone(self):
        return self._rows[0] if self._rows else ("enterprise_documents",)

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, log: list[tuple[str, object]], rows=None) -> None:
        self._log = log
        self._rows = rows

    def cursor(self):
        return _FakeCursor(self._log, rows=self._rows)

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass

    def close(self) -> None:
        pass


def test_build_pg_where_clause_includes_metadata_and_acl():
    filters = MetadataFilter(
        doc_ids=["doc1"],
        file_types=[FileType.PDF],
        page_min=2,
    )
    viewer = UserPrincipal(
        user_id="u_viewer",
        username="viewer",
        role=Role.VIEWER,
        groups=["engineering"],
    )
    where_sql, params = build_pg_where_clause(filters=filters, user=viewer)
    assert "payload->>'doc_id' = ANY(%s)" in where_sql
    assert "payload->>'file_type' = ANY(%s)" in where_sql
    assert "(payload->>'page_start')::int >= %s" in where_sql
    assert "payload->>'owner_id' = %s" in where_sql
    assert "allowed_groups" in where_sql
    assert ["doc1"] in params
    assert ["pdf"] in params
    assert 2 in params
    assert ["engineering"] in params

    admin = UserPrincipal(user_id="u_admin", username="admin", role=Role.ADMIN)
    admin_where, _ = build_pg_where_clause(filters=None, user=admin)
    assert admin_where == ""


def test_pgvector_store_upsert_and_search_sql():
    log: list[tuple[str, object]] = []
    rows = [({"chunk_id": "c1", "doc_id": "d1", "text": "hello"}, 0.92)]
    store = PgVectorStore(
        database_url="postgresql://postgres:pw@db.example.supabase.co:5432/postgres",
        table_name="enterprise_documents",
        private_mode=False,
        conn_factory=lambda: _FakeConn(log, rows=rows),
    )

    chunk = DocumentChunk(
        chunk_id="c1",
        doc_id="d1",
        filename="guide.md",
        file_type=FileType.MARKDOWN,
        chunk_index=0,
        text="hello",
        char_count=5,
        word_count=1,
    )
    stored = store.upsert_chunks([chunk], [[0.1, 0.2, 0.3]])
    assert stored == 1
    assert any("CREATE EXTENSION IF NOT EXISTS vector" in sql for sql, _ in log)
    assert any("INSERT INTO enterprise_documents" in sql for sql, _ in log)

    hits = store.search([0.1, 0.2, 0.3], limit=5)
    assert len(hits) == 1
    assert hits[0][0]["chunk_id"] == "c1"
    assert hits[0][1] == pytest.approx(0.92)


def test_vector_store_and_embedding_factories():
    pg_settings = Settings(
        vector_store_backend="auto",
        database_url="postgresql://postgres:pw@db.example.supabase.co:5432/postgres",
        private_mode=False,
        embedding_provider="api",
        embedding_api_base="https://api.openai.com/v1",
        embedding_api_key="sk-test",
        embedding_model="text-embedding-3-small",
    )
    assert isinstance(build_vector_store(pg_settings), PgVectorStore)
    assert isinstance(build_embedding_provider(pg_settings), OpenAICompatibleEmbeddingProvider)

    qdrant_settings = Settings(vector_store_backend="auto", database_url=None, local_path=":memory:")
    assert isinstance(build_vector_store(qdrant_settings), QdrantVectorStore)


def test_api_embedding_provider_respects_private_mode():
    provider = OpenAICompatibleEmbeddingProvider(
        api_base="https://api.openai.com/v1",
        api_key="sk-test",
        private_mode=True,
    )
    with pytest.raises(ExternalTransmissionBlockedError):
        provider.embed_documents(["hello"])


def test_retrieval_skips_reranker_when_disabled():
    class _FailIfCalledReranker:
        def score(self, query: str, documents: list[str]) -> list[float]:
            raise AssertionError("Reranker should not be called when reranker_enabled=False")

    class _DummyEmbedder:
        dimension = 3

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[0.5, 0.5, 0.5] for _ in texts]

    settings = Settings(
        reranker_enabled=False,
        qdrant_local_path=":memory:",
        retrieval_enable_multi_query=False,
        retrieval_enable_query_rewriting=False,
    )
    pipeline = RetrievalPipeline(
        settings=settings,
        embedding_provider=_DummyEmbedder(),
        reranker_provider=_FailIfCalledReranker(),
    )
    resp = pipeline.retrieve("test query", mode=RetrievalMode.SEMANTIC, rerank=True)
    assert resp.reranked is False


def test_nvidia_nim_embedding_sends_input_type(monkeypatch):
    captured: list[dict[str, object]] = []

    class _FakeResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, object]:
            return {"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]}

    class _FakeHttpxClient:
        def __init__(self, **_kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, _url: str, headers=None, json=None):
            del headers
            captured.append(dict(json or {}))
            return _FakeResponse()

    monkeypatch.setattr("rag_engine.ingestion.embeddings.httpx.Client", _FakeHttpxClient)

    provider = OpenAICompatibleEmbeddingProvider(
        api_base="https://integrate.api.nvidia.com/v1",
        api_key="nvapi-test",
        model_name="nvidia/llama-3.2-nv-embedqa-1b-v2",
        private_mode=False,
    )
    assert provider.send_input_type is True
    provider.embed_documents(["doc chunk"])
    provider.embed_query("search question")

    assert captured[0]["input_type"] == "passage"
    assert captured[1]["input_type"] == "query"


def test_api_embedding_handles_missing_index_field(monkeypatch):
    class _FakeResponse:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, object]:
            # Gemini OpenAI-compat /embeddings omits "index" on items
            return {"data": [{"embedding": [0.25, 0.75]}]}

    class _FakeHttpxClient:
        def __init__(self, **_kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, _url: str, headers=None, json=None):
            del headers, json
            return _FakeResponse()

    monkeypatch.setattr("rag_engine.ingestion.embeddings.httpx.Client", _FakeHttpxClient)

    provider = OpenAICompatibleEmbeddingProvider(
        api_base="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key="gemini-test",
        model_name="gemini-embedding-001",
        private_mode=False,
    )
    assert provider.embed_query("hello") == [0.25, 0.75]


def test_ingestion_pipeline_with_pgvector_store():
    from rag_engine.ingestion import DocumentIngestionPipeline

    log: list[tuple[str, object]] = []
    store = PgVectorStore(
        database_url="postgresql://postgres:pw@db.example.supabase.co:5432/postgres",
        table_name="enterprise_documents",
        private_mode=False,
        conn_factory=lambda: _FakeConn(log),
    )

    class _DummyEmbedder:
        dimension = 3

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[0.1, 0.2, 0.3] for _ in texts]

    pipeline = DocumentIngestionPipeline(
        settings=Settings(chunk_size=300, chunk_overlap=30, min_chunk_size=5),
        embedding_provider=_DummyEmbedder(),
        vector_store=store,
    )
    result = pipeline.ingest_bytes(b"Hello Supabase pgvector!", "note.txt")
    assert result.collection == "enterprise_documents"
    assert result.vectors_stored == 1
