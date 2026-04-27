import os
from dataclasses import dataclass

from dotenv import load_dotenv


class ConfigError(RuntimeError):
    """Raised when the application configuration is incomplete."""


@dataclass(frozen=True)
class AppConfig:
    deepseek_api_key: str
    deepseek_base_url: str = "https://api.deepseek.com"
    default_model: str = "deepseek-chat"
    server_host: str = "127.0.0.1"
    server_port: int = 7860
    chunk_size: int = 900
    chunk_overlap: int = 120
    retrieval_k: int = 5


def load_config() -> AppConfig:
    load_dotenv()

    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise ConfigError(
            "Missing DEEPSEEK_API_KEY. Add it to your environment or a .env file."
        )

    default_model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip() or "deepseek-chat"

    return AppConfig(
        deepseek_api_key=api_key,
        deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip(),
        default_model=default_model,
        server_host=os.getenv("APP_HOST", "127.0.0.1").strip(),
        server_port=int(os.getenv("APP_PORT", "7860")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "900")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        retrieval_k=int(os.getenv("RETRIEVAL_K", "5")),
    )
