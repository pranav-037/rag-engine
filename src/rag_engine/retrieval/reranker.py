"""Cross-encoder reranking using FastEmbed TextCrossEncoder."""

from typing import Protocol

from rag_engine.retrieval.models import RetrievedChunk


class RerankerProvider(Protocol):
    """Protocol for cross-encoder relevance scorers."""

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Return relevance scores aligned with documents."""
        ...


class FastEmbedCrossEncoder:
    """Lazy-loaded local ONNX cross-encoder reranker via FastEmbed."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Score (query, document) pairs using the cross-encoder."""
        if not documents:
            return []
        model = self._get_model()
        return [float(s) for s in model.rerank(query, documents)]


class CrossEncoderReranker:
    """Reranks candidate RetrievedChunk items using a cross-encoder model."""

    def __init__(self, provider: RerankerProvider | None = None, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        self.provider = provider or FastEmbedCrossEncoder(model_name=model_name)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Score candidates against query and return them sorted by rerank_score."""
        if not candidates:
            return []

        scores = self.provider.score(query, [c.text for c in candidates])
        reranked = [
            chunk.model_copy(update={"score": score, "rerank_score": score})
            for chunk, score in zip(candidates, scores)
        ]
        reranked.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        return reranked[:top_k] if top_k is not None else reranked
