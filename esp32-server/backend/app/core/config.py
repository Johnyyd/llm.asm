from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # Local AI: llm.asm Phase 1 `asm-llm`, Qwen3 `.asmbin`, no cloud providers.
    ASM_LLM: str = "asm-llm"
    ASM_MODEL: str = "models/qwen3-1.7b-q8_0.asmbin"
    ASM_THREADS: int = 4
    ASM_CTX: int = 4096
    ASM_MAX_TOKENS: int = 1024
    ASM_TIMEOUT: int = 300

    WYOMING_STT_URI: str = "tcp://localhost:10300"
    WYOMING_TTS_URI: str = "tcp://localhost:10200"
    WYOMING_TIMEOUT: int = 120

    ESP32_IP: str = "127.0.0.1"
    HA_URL: Optional[str] = "http://localhost:8123"
    HA_TOKEN: Optional[str] = None

    class Config:
        env_file = ".env"
        extra = "ignore"   # tolerate legacy OPENROUTER_*/GROQ_MODEL entries; do not reuse cloud LLM

settings = Settings()
