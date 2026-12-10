import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

try:  # trust the OS certificate store (fixes SSL errors behind antivirus/corporate proxies)
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

_root = Path(__file__).resolve().parents[2]
# Files are read in order; later files win, and blank values never overwrite a set one.
for _f in (_root / ".env", _root / "backend" / ".env", _root / ".env.example"):
    for _k, _v in dotenv_values(_f).items():
        if _v:
            os.environ[_k] = _v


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
    embedding_backend: str = os.getenv("EMBEDDING_BACKEND", "fastembed")  # fastembed | hash
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    semantic_weight: float = float(os.getenv("SEMANTIC_WEIGHT", "0.7"))  # rest is keyword (TF-IDF)


settings = Settings()
