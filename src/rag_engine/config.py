"""Application configuration for the document ingestion pipeline."""

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Vector store settings ("auto", "qdrant", or "pgvector")
    vector_store_backend: str = "auto"
    database_url: Optional[str] = None
    pgvector_table: str = "enterprise_documents"

    # Qdrant vector store settings
    qdrant_url: Optional[str] = None
    qdrant_api_key: Optional[str] = None
    qdrant_local_path: str = "./data/qdrant"
    qdrant_collection: str = "enterprise_documents"

    # Embedding settings ("fastembed" or "api")
    embedding_provider: str = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32
    embedding_api_base: Optional[str] = None
    embedding_api_key: Optional[str] = None

    # Chunking settings
    chunk_size: int = 1000
    chunk_overlap: int = 150
    min_chunk_size: int = 50

    # OCR settings
    ocr_enabled: bool = True
    ocr_dpi: int = 200
    ocr_min_text_threshold: int = 30

    # Upload validation
    max_file_size_mb: int = 50

    # Retrieval & reranking settings
    reranker_enabled: bool = True
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    retrieval_default_top_k: int = 5
    retrieval_candidate_multiplier: int = 3
    hybrid_rrf_k: int = 60
    hybrid_semantic_weight: float = 0.6
    hybrid_keyword_weight: float = 0.4
    retrieval_enable_query_rewriting: bool = True
    retrieval_enable_multi_query: bool = True
    retrieval_max_query_variants: int = 3
    retrieval_enable_metadata_expansion: bool = True
    retrieval_enable_adaptive_top_k: bool = False
    retrieval_adaptive_min_k: int = 1
    retrieval_adaptive_score_drop_ratio: float = 0.5

    # LLM & answer generation settings (local Ollama by default; online APIs optional)
    llm_api_base: str = "http://localhost:11434/v1"
    llm_api_key: Optional[str] = None
    llm_model: str = "qwen3"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1200
    llm_timeout_seconds: float = 120.0
    generation_min_evidence_score: float = 0.0
    generation_min_chunks: int = 1

    # Enterprise security settings
    auth_enabled: bool = True
    auth_secret_key: str = "change-me-in-production-enterprise-rag-secret"
    auth_token_ttl_minutes: int = 480
    seed_demo_users: bool = True
    service_api_key: Optional[str] = None
    private_mode: bool = True
    audit_log_path: str = "./data/audit/audit.jsonl"

    # Deployment & HTTP settings
    cors_origins: str = ""


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
