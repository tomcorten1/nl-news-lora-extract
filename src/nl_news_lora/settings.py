from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    project_root: Path = Path.cwd()
    feeds_config: Path = Path("config/feeds.yaml")
    database_path: Path = Path("data/news.db")
    processed_dir: Path = Path("data/processed")

    # Ollama labeling
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2"
    ollama_timeout_s: float = 120.0

    # Training / inference
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    adapter_path: Path = Path("artifacts/lora_adapter")
    max_seq_length: int = 1024


settings = Settings()
