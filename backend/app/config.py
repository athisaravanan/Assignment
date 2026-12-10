import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    model: str = os.getenv("LLM_MODEL", "claude-haiku-5-5")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
    max_tokens: int = int(os.getenv("MAX_TOKENS", "1200"))
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_MB", "5")) * 1024 * 1024
    max_docs: int = int(os.getenv("MAX_DOCS", "8"))
    top_k_per_doc: int = int(os.getenv("TOP_K_PER_DOC", "4"))
    max_question_chars: int = int(os.getenv("MAX_QUESTION_CHARS", "1000"))
    history_turns: int = int(os.getenv("HISTORY_TURNS", "6"))
    chunk_chars: int = int(os.getenv("CHUNK_CHARS", "900"))


settings = Settings()
