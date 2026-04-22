from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
APP_DIR = ROOT_DIR / "app"


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    app_name: str = "Mirabel"
    default_language: str = "Russian"
    llm_provider: str = os.getenv("MIRABEL_LLM_PROVIDER", "openai-compatible")
    llm_base_url: str = os.getenv("MIRABEL_LLM_BASE_URL", "http://localhost:1234/v1")
    llm_api_key: str = os.getenv("MIRABEL_LLM_API_KEY", "lm-studio")
    llm_model: str = os.getenv("MIRABEL_LLM_MODEL", "gigachat3.1-lightning-uncensored")
    sleep_fast_model: str = os.getenv("MIRABEL_SLEEP_FAST_MODEL", os.getenv("MIRABEL_LLM_MODEL", "gigachat3.1-lightning-uncensored"))
    ollama_num_ctx: int = int(os.getenv("MIRABEL_OLLAMA_NUM_CTX", "8192"))
    request_timeout: int = int(os.getenv("MIRABEL_REQUEST_TIMEOUT", "300"))
    max_history_messages: int = int(os.getenv("MIRABEL_MAX_HISTORY_MESSAGES", "12"))
    max_memory_items: int = int(os.getenv("MIRABEL_MAX_MEMORY_ITEMS", "8"))
    debug: bool = os.getenv("MIRABEL_DEBUG", "0").lower() in {"1", "true", "yes", "on"}
    progressive_render_enabled: bool = _env_flag("MIRABEL_PROGRESSIVE_RENDER", True)
    progressive_render_real_streaming_enabled: bool = _env_flag("MIRABEL_REAL_STREAMING", True)
    real_streaming_enabled: bool = _env_flag("MIRABEL_REAL_STREAMING", True)
    real_streaming_timeout_ms: int = int(os.getenv("MIRABEL_REAL_STREAMING_TIMEOUT_MS", "0"))
    progressive_render_chunk_chars: int = int(os.getenv("MIRABEL_PROGRESSIVE_RENDER_CHUNK_CHARS", "36"))
    progressive_render_delay_ms: int = int(os.getenv("MIRABEL_PROGRESSIVE_RENDER_DELAY_MS", "18"))
    progressive_render_min_chars: int = int(os.getenv("MIRABEL_PROGRESSIVE_RENDER_MIN_CHARS", "80"))
    voice_enabled: bool = _env_flag("MIRABEL_VOICE_ENABLED", True)
    voice_stt_model: str = os.getenv("MIRABEL_VOICE_STT_MODEL", "small")
    voice_stt_device: str = os.getenv("MIRABEL_VOICE_STT_DEVICE", "cpu")
    voice_stt_compute_type: str = os.getenv("MIRABEL_VOICE_STT_COMPUTE_TYPE", "int8")
    voice_stt_language: str = os.getenv("MIRABEL_VOICE_STT_LANGUAGE", "auto")
    voice_sample_rate: int = int(os.getenv("MIRABEL_VOICE_SAMPLE_RATE", "16000"))
    tts_backend: str = os.getenv("MIRABEL_TTS_BACKEND", "auto")
    voice_tts_voice: str = os.getenv("MIRABEL_VOICE_TTS_VOICE", "af_heart")
    voice_tts_lang_code: str = os.getenv("MIRABEL_VOICE_TTS_LANG_CODE", "a")
    voice_tts_speed: float = float(os.getenv("MIRABEL_VOICE_TTS_SPEED", "1.0"))
    voice_silero_language: str = os.getenv("MIRABEL_VOICE_SILERO_LANGUAGE", "ru")
    voice_silero_model: str = os.getenv("MIRABEL_VOICE_SILERO_MODEL", "v4_ru")
    voice_silero_speaker: str = os.getenv("MIRABEL_VOICE_SILERO_SPEAKER", "baya")
    voice_silero_sample_rate: int = int(os.getenv("MIRABEL_VOICE_SILERO_SAMPLE_RATE", "48000"))
    voice_xtts_base_url: str = os.getenv("MIRABEL_XTTS_BASE_URL", os.getenv("MIRABEL_LLM_BASE_URL", "http://localhost:1234/v1"))
    voice_xtts_api_key: str = os.getenv("MIRABEL_XTTS_API_KEY", os.getenv("MIRABEL_LLM_API_KEY", "lm-studio"))
    voice_xtts_model: str = os.getenv("MIRABEL_XTTS_MODEL", "GenMedLabs/xtts-gguf/xtts_v2_q4_k.gguf")
    voice_xtts_voice: str = os.getenv("MIRABEL_XTTS_VOICE", "default")
    prompts_dir: Path = APP_DIR / "prompts"
    data_dir: Path = APP_DIR / "storage" / "data"
    memory_path: Path = data_dir / "memory.json"
    conversations_dir: Path = data_dir / "conversations"
    summaries_dir: Path = data_dir / "summaries"
    diary_dir: Path = data_dir / "diary"

    def validate(self) -> None:
        provider = self.llm_provider.lower()
        if provider not in {"ollama", "openai-compatible"}:
            raise ValueError(
                "Unsupported MIRABEL_LLM_PROVIDER. Use 'ollama' or 'openai-compatible'."
            )
        if not self.llm_base_url:
            raise ValueError("MIRABEL_LLM_BASE_URL is empty.")
        if not self.llm_model:
            raise ValueError("MIRABEL_LLM_MODEL is empty.")
        if self.ollama_num_ctx < 1024:
            raise ValueError("MIRABEL_OLLAMA_NUM_CTX must be at least 1024.")


def ensure_storage(settings: Settings) -> None:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.conversations_dir.mkdir(parents=True, exist_ok=True)
    settings.summaries_dir.mkdir(parents=True, exist_ok=True)
    settings.diary_dir.mkdir(parents=True, exist_ok=True)
    if not settings.memory_path.exists():
        settings.memory_path.write_text("[]", encoding="utf-8")


settings = Settings()
