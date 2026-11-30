"""Environment configuration. Secrets stay in the environment or a gitignored .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _csv(name: str, default: str) -> list[str]:
    raw = os.environ.get(name, default)
    return [part.strip() for part in raw.split(",") if part.strip()]


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    groq_api_key: str
    groq_model: str
    groq_fallbacks: list[str]
    xai_api_key: str
    xai_model: str
    xai_base_url: str
    embed_model: str
    rerank: bool
    rerank_model: str
    data_dir: Path
    ocr: bool
    max_pages: int
    max_upload_mb: int
    context_chars: int
    groq_timeout: float
    app_password: str
    cursor_api_key: str = ""
    cursor_api_base: str = "https://api.cursor.com"
    cursor_agent_id: str = ""
    cursor_environment_id: str = ""
    cursor_model_id: str = "composer-2.5"
    cursor_timeout: float = 120
    cursor_max_runs: int = 5
    cursor_mcp_reviewed: str = ""
    cursor_inheritance_reviewed: bool = False
    cursor_ai_always_on: bool = False

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    data_dir = Path(os.environ.get("DIW_DATA_DIR", "data"))
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    return Settings(
        llm_provider=os.environ.get("DIW_LLM_PROVIDER", "groq").strip().lower(),
        groq_api_key=os.environ.get("GROQ_API_KEY", "").strip(),
        # Llama 3.3 70B is the requested model. On developer-tier Groq accounts
        # it has been enterprise-only since 2026-08-16, so the client falls
        # through groq_fallbacks (a current Qwen model, then gpt-oss).
        groq_model=os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
        groq_fallbacks=_csv("GROQ_MODEL_FALLBACKS", "qwen/qwen3.8-27b,openai/gpt-oss-120b"),
        xai_api_key=os.environ.get("XAI_API_KEY", "").strip(),
        xai_model=os.environ.get("XAI_MODEL", "grok-4.7").strip(),
        xai_base_url=os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1").strip(),
        embed_model=os.environ.get("DIW_EMBED_MODEL", "BAAI/bge-small-en-v1.5").strip(),
        rerank=_flag("DIW_RERANK", True),
        rerank_model=os.environ.get("DIW_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2").strip(),
        data_dir=data_dir,
        ocr=_flag("DIW_OCR", True),
        max_pages=int(os.environ.get("DIW_MAX_PAGES", "500")),
        max_upload_mb=int(os.environ.get("DIW_MAX_UPLOAD_MB", "100")),
        context_chars=int(os.environ.get("DIW_CONTEXT_CHARS", "24000")),
        groq_timeout=float(os.environ.get("DIW_GROQ_TIMEOUT", "60")),
        app_password=os.environ.get("DIW_APP_PASSWORD", ""),
        cursor_api_key=os.environ.get("CURSOR_API_KEY", "").strip(),
        cursor_api_base=os.environ.get("CURSOR_API_BASE", "https://api.cursor.com").strip(),
        cursor_agent_id=os.environ.get("DIW_CURSOR_AGENT_ID", "").strip(),
        cursor_environment_id=os.environ.get("DIW_CURSOR_ENVIRONMENT_ID", "").strip(),
        cursor_model_id=os.environ.get("DIW_CURSOR_MODEL_ID", "composer-2.5").strip(),
        cursor_timeout=float(os.environ.get("DIW_CURSOR_TIMEOUT", "120")),
        cursor_max_runs=int(os.environ.get("DIW_CURSOR_MAX_RUNS", "5")),
        cursor_mcp_reviewed=os.environ.get("DIW_CURSOR_MCP_REVIEWED_VERSION", "").strip(),
        cursor_inheritance_reviewed=_flag("DIW_CURSOR_INHERITANCE_REVIEWED", False),
        cursor_ai_always_on=_flag("DIW_CURSOR_AI_ALWAYS_ON", False),
    )
