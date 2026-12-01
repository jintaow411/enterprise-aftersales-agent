"""Centralized application configuration with automatic .env loading."""

import os
from pathlib import Path
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    """Runtime settings for DeepSeek LLM, Hybrid RAG, HITL gates, and tracing."""

    deepseek_api_key: str = Field(default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", ""))
    deepseek_base_url: str = Field(
        default_factory=lambda: os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    )
    deepseek_model: str = Field(
        default_factory=lambda: os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    )

    embedding_provider: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "local")
    )
    embedding_model: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    )
    reranker_model: str = Field(
        default_factory=lambda: os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    )
    use_lightweight_retriever: bool = Field(
        default_factory=lambda: _env_bool("USE_LIGHTWEIGHT_RETRIEVER", False)
    )

    rerank_min_score: float = Field(
        default_factory=lambda: float(os.getenv("RERANK_MIN_SCORE", "0.45"))
    )
    refund_hitl_threshold_cny: float = Field(
        default_factory=lambda: float(os.getenv("REFUND_HITL_THRESHOLD_CNY", "500.0"))
    )
    semantic_cache_ttl_seconds: int = Field(
        default_factory=lambda: int(os.getenv("SEMANTIC_CACHE_TTL_SECONDS", "600"))
    )

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[1])
    sqlite_db_path: Path = Field(
        default_factory=lambda: Path(os.getenv("SQLITE_DB_PATH", "data/mock_erp.db"))
    )
    trace_log_path: Path = Field(
        default_factory=lambda: Path(os.getenv("TRACE_LOG_PATH", "data/traces/agent_traces.jsonl"))
    )

    def resolved_db_path(self) -> Path:
        return (
            self.sqlite_db_path
            if self.sqlite_db_path.is_absolute()
            else self.project_root / self.sqlite_db_path
        )

    def resolved_kb_dir(self) -> Path:
        return self.project_root / "data" / "knowledge_base"

    def resolved_trace_path(self) -> Path:
        return (
            self.trace_log_path
            if self.trace_log_path.is_absolute()
            else self.project_root / self.trace_log_path
        )


settings = Settings()
