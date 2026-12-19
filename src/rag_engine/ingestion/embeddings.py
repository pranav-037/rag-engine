"""Embedding provider abstraction, FastEmbed local ONNX, and OpenAI-compatible API implementation."""

from typing import Optional, Protocol

import httpx

from rag_engine.config import Settings
from rag_engine.security.private_mode import validate_private_endpoint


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


class OpenAICompatibleEmbeddingProvider:
    """HTTP embedding provider calling an OpenAI-compatible /embeddings endpoint."""

    def __init__(
        self,
        api_base: str = "https://api.openai.com/v1",
        api_key: Optional[str] = None,
        model_name: str = "text-embedding-3-small",
        batch_size: int = 32,
        timeout_seconds: float = 60.0,
        private_mode: bool = True,
        send_input_type: Optional[bool] = None,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.batch_size = batch_size
        self.timeout_seconds = timeout_seconds
        self.private_mode = private_mode
        self.send_input_type = (
            send_input_type
            if send_input_type is not None
            else ("integrate.api.nvidia.com" in self.api_base.lower())
        )
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        """Determine embedding dimension lazily via a probe request if not yet known."""
        if self._dimension is None:
            probe = self.embed_documents(["dimension probe"])
            self._dimension = len(probe[0])
        return self._dimension

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        if not texts:
            return []
        validate_private_endpoint(
            self.api_base,
            private_mode=self.private_mode,
            service_name="Embedding API",
        )
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout_seconds) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                payload: dict[str, object] = {"model": self.model_name, "input": batch}
                if self.send_input_type:
                    payload["input_type"] = input_type
                response = client.post(
                    f"{self.api_base}/embeddings",
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
                raw_items = response.json()["data"]
                ordered = sorted(
                    enumerate(raw_items),
                    key=lambda pair: pair[1].get("index", pair[0]),
                )
                vectors.extend([list(map(float, item["embedding"])) for _, item in ordered])

        if vectors:
            self._dimension = len(vectors[0])
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate dense vectors for document chunks via POST /embeddings."""
        return self._embed(texts, input_type="passage")

    def embed_query(self, query: str) -> list[float]:
        """Generate a dense vector for a search query via POST /embeddings."""
        return self._embed([query], input_type="query")[0]


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Construct the configured embedding provider (fastembed or api)."""
    provider_kind = settings.embedding_provider.strip().lower()
    if provider_kind == "api":
        return OpenAICompatibleEmbeddingProvider(
            api_base=settings.embedding_api_base or settings.llm_api_base,
            api_key=settings.embedding_api_key or settings.llm_api_key,
            model_name=settings.embedding_model,
            batch_size=settings.embedding_batch_size,
            timeout_seconds=settings.llm_timeout_seconds,
            private_mode=settings.private_mode,
        )
    return FastEmbedProvider(
        model_name=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
    )
