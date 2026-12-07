"""LLM provider abstraction and OpenAI-compatible HTTP client."""

from typing import Optional, Protocol

import httpx

from rag_engine.security.private_mode import validate_private_endpoint


class LLMConfigurationError(RuntimeError):
    """Raised when an LLM call is attempted without required configuration."""


class LLMProvider(Protocol):
    """Protocol for chat/completion LLM backends."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a raw text/JSON completion from system and user prompts."""
        ...


class OpenAICompatibleLLM:
    """HTTP client for OpenAI-compatible /chat/completions endpoints (OpenAI, Ollama, vLLM)."""

    def __init__(
        self,
        api_base: str = "https://api.openai.com/v1",
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.1,
        max_tokens: int = 1200,
        timeout_seconds: float = 60.0,
        private_mode: bool = True,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.private_mode = private_mode

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Call /chat/completions and return the assistant message content."""
        validate_private_endpoint(
            self.api_base,
            private_mode=self.private_mode,
            service_name="LLM API",
        )
        if not self.api_key and "localhost" not in self.api_base and "127.0.0.1" not in self.api_base:
            raise LLMConfigurationError(
                "LLM_API_KEY is not configured. Set LLM_API_KEY in .env or point LLM_API_BASE to a local server."
            )

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(
                f"{self.api_base}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        return data["choices"][0]["message"]["content"]
