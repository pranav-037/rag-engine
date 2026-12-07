"""Embedding provider abstraction and FastEmbed local ONNX implementation."""

from typing import Protocol


class EmbeddingProvider(Protocol):
    """Protocol for dense text embedding generators."""

    @property
    def dimension(self) -> int:
        """Return the dimensionality of generated embedding vectors."""
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate dense embedding vectors for a list of text chunks."""
        ...


class FastEmbedProvider:
    """Local ONNX-based embedding provider powered by FastEmbed."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._dimension: int | None = None

    def _get_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    @property
    def dimension(self) -> int:
        """Lazily determine embedding dimension from the loaded model."""
        if self._dimension is None:
            model = self._get_model()
            probe = list(model.embed(["dimension probe"]))
            self._dimension = len(probe[0])
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized dense vectors for each input text."""
        if not texts:
            return []
        model = self._get_model()
        vectors = list(model.embed(texts, batch_size=self.batch_size))
        self._dimension = len(vectors[0])
        return [vec.tolist() for vec in vectors]
