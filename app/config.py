"""
Application configuration.

All settings are read from environment variables (or a local .env file).
No API keys are required because the LLM runs locally through Ollama.
"""

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Vector store
    chroma_dir: str = "./chroma_data"
    collection_name: str = "documents"

    # Embeddings
    embedding_model: str = "all-MiniLM-L6-v2"

    # Chunking
    chunk_strategy: str = "recursive"  # "recursive" or "semantic"
    chunk_size: int = 500
    chunk_overlap: int = 50

    # Semantic chunking
    semantic_threshold: float = 0.5  # cosine distance above which a new chunk starts

    # Retrieval
    top_k: int = 4

    # Query expansion (HyDE-style hypothetical answer as a second query)
    query_expansion_enabled: bool = True

    # Reranking (cross-encoder over the bi-encoder candidates)
    rerank_enabled: bool = True
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 12

    # Hybrid search (BM25 + Vector with RRF)
    hybrid_search_enabled: bool = True

    # Ollama (local LLM, no API key needed)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:latest"
    ollama_timeout_seconds: int = 120

    # CORS — restrict to the origins that actually call this service.
    # Comma-separated list, e.g. "http://localhost:8080,http://localhost:3000"
    allowed_origins: str = "http://localhost:8080"

    # Logging
    log_level: str = "INFO"
    json_logs: bool = False

    # Validation bounds
    max_question_length: int = 2000
    max_top_k: int = 50

    # Ollama generation retries
    ollama_max_retries: int = 2
    ollama_base_backoff_seconds: float = 2.0

    # --- Validators ---

    @field_validator("chunk_strategy")
    @classmethod
    def validate_chunk_strategy(cls, v: str) -> str:
        if v not in ("recursive", "semantic"):
            raise ValueError("chunk_strategy must be 'recursive' or 'semantic'")
        return v

    @field_validator("chunk_size")
    @classmethod
    def validate_chunk_size(cls, v: int) -> int:
        if v < 100 or v > 5000:
            raise ValueError("chunk_size must be between 100 and 5000")
        return v

    @field_validator("chunk_overlap")
    @classmethod
    def validate_chunk_overlap(cls, v: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 500)
        if v < 0:
            raise ValueError("chunk_overlap must be >= 0")
        if v >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        return v

    @field_validator("semantic_threshold")
    @classmethod
    def validate_semantic_threshold(cls, v: float) -> float:
        if v < 0.0 or v > 1.0:
            raise ValueError("semantic_threshold must be between 0.0 and 1.0")
        return v

    @field_validator("top_k")
    @classmethod
    def validate_top_k(cls, v: int) -> int:
        if v < 1 or v > 100:
            raise ValueError("top_k must be between 1 and 100")
        return v

    @field_validator("rerank_candidates")
    @classmethod
    def validate_rerank_candidates(cls, v: int) -> int:
        if v < 1 or v > 200:
            raise ValueError("rerank_candidates must be between 1 and 200")
        return v

    @field_validator("ollama_timeout_seconds")
    @classmethod
    def validate_ollama_timeout(cls, v: int) -> int:
        if v < 10 or v > 600:
            raise ValueError("ollama_timeout_seconds must be between 10 and 600")
        return v

    @field_validator("ollama_max_retries")
    @classmethod
    def validate_ollama_retries(cls, v: int) -> int:
        if v < 0 or v > 10:
            raise ValueError("ollama_max_retries must be between 0 and 10")
        return v

    @field_validator("ollama_base_backoff_seconds")
    @classmethod
    def validate_ollama_backoff(cls, v: float) -> float:
        if v < 0.1 or v > 60.0:
            raise ValueError("ollama_base_backoff_seconds must be between 0.1 and 60.0")
        return v

    @field_validator("max_question_length")
    @classmethod
    def validate_max_question_length(cls, v: int) -> int:
        if v < 10 or v > 10000:
            raise ValueError("max_question_length must be between 10 and 10000")
        return v

    @field_validator("max_top_k")
    @classmethod
    def validate_max_top_k(cls, v: int) -> int:
        if v < 1 or v > 200:
            raise ValueError("max_top_k must be between 1 and 200")
        return v

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        v = v.upper()
        if v not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ValueError("log_level must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL")
        return v

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


# Single settings instance used across the app
settings = Settings()
