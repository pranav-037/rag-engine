"""Tests for context-aware answer generation, citations, warnings, and evidence gating."""

import json

from rag_engine.config import Settings
from rag_engine.generation import AnswerGenerator
from rag_engine.ingestion import DocumentIngestionPipeline, QdrantVectorStore
from rag_engine.retrieval import RetrievalMode, RetrievalPipeline


class SimpleEmbeddingProvider:
    """Deterministic embedding provider for generation tests."""

    dimension = 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            t = text.lower()
            v = [
                1.0 if "rotate" in t or "key" in t else 0.1,
                1.0 if "qdrant" in t or "backup" in t else 0.1,
                1.0 if "mfa" in t or "auth" in t else 0.1,
                0.2,
            ]
            norm = sum(x * x for x in v) ** 0.5
            vectors.append([x / norm for x in v])
        return vectors


class SimpleReranker:
    """Overlap-based reranker stub."""

    def score(self, query: str, documents: list[str]) -> list[float]:
        q = set(query.lower().split())
        return [float(len(q & set(d.lower().split()))) / max(len(q), 1) for d in documents]


class StubLLMProvider:
    """Deterministic LLM stub returning structured JSON."""

    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls = 0

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        assert "Context Passages:" in user_prompt
        return json.dumps(self.payload)


def _setup_generator(llm_payload: dict, min_score: float = 0.0) -> tuple[AnswerGenerator, StubLLMProvider]:
    store = QdrantVectorStore(collection_name="gen_test", local_path=":memory:")
    embedder = SimpleEmbeddingProvider()
    settings = Settings(
        chunk_size=300,
        chunk_overlap=30,
        min_chunk_size=10,
        generation_min_evidence_score=min_score,
    )
    ingest = DocumentIngestionPipeline(
        settings=settings,
        embedding_provider=embedder,
        vector_store=store,
    )
    ingest.ingest_bytes(
        content=(
            b"# Key Rotation Runbook\n"
            b"Rotate API keys every 90 days. Step 1: Generate a new key in Vault. "
            b"Step 2: Update service secrets. Warning: Revoking the old key immediately causes downtime."
        ),
        filename="key_rotation.md",
        doc_id="doc_keys",
    )
    retrieval = RetrievalPipeline(
        settings=settings,
        embedding_provider=embedder,
        vector_store=store,
        reranker_provider=SimpleReranker(),
    )
    llm = StubLLMProvider(llm_payload)
    return AnswerGenerator(retrieval_pipeline=retrieval, llm_provider=llm, settings=settings), llm


def test_generates_grounded_answer_with_citations_steps_and_warnings():
    generator, llm = _setup_generator(
        {
            "sufficient_evidence": True,
            "direct_answer": "API keys must be rotated every 90 days via Vault [1].",
            "step_by_step_instructions": [
                "Generate a new key in Vault.",
                "Update service secrets before revoking the old key.",
            ],
            "cited_source_ids": [1],
            "warnings": ["Revoking the old key immediately causes downtime."],
        }
    )

    result = generator.generate(query="How do I rotate API keys?", mode=RetrievalMode.HYBRID)
    assert llm.calls == 1
    assert result.sufficient_evidence is True
    assert "90 days" in result.direct_answer
    assert len(result.step_by_step_instructions) == 2
    assert len(result.citations) == 1
    assert result.citations[0].filename == "key_rotation.md"
    assert result.citations[0].section_title == "Key Rotation Runbook"
    assert result.warnings == ["Revoking the old key immediately causes downtime."]
    assert len(result.supporting_documents) == 1
    assert result.supporting_documents[0].doc_id == "doc_keys"


def test_insufficient_evidence_pre_gate_and_llm_gate():
    # Pre-gate: empty knowledge base
    empty_store = QdrantVectorStore(collection_name="empty_gen", local_path=":memory:")
    settings = Settings()
    retrieval = RetrievalPipeline(
        settings=settings,
        embedding_provider=SimpleEmbeddingProvider(),
        vector_store=empty_store,
        reranker_provider=SimpleReranker(),
    )
    llm = StubLLMProvider({"sufficient_evidence": True, "direct_answer": "Should not be called"})
    empty_gen = AnswerGenerator(retrieval_pipeline=retrieval, llm_provider=llm, settings=settings)

    res_empty = empty_gen.generate(query="What is the vacation policy?")
    assert llm.calls == 0
    assert res_empty.sufficient_evidence is False
    assert "cannot answer" in res_empty.direct_answer.lower() or "sufficient evidence" in res_empty.direct_answer.lower()

    # LLM gate: context exists but doesn't answer the question
    generator, llm2 = _setup_generator(
        {
            "sufficient_evidence": False,
            "direct_answer": "The knowledge base does not contain sufficient evidence to answer reliably.",
            "step_by_step_instructions": [],
            "cited_source_ids": [],
            "warnings": ["No information about employee vacation policy was found."],
        }
    )
    res_unanswered = generator.generate(query="What is the vacation policy?")
    assert llm2.calls == 1
    assert res_unanswered.sufficient_evidence is False
    assert res_unanswered.citations == []
    assert res_unanswered.supporting_documents == []
