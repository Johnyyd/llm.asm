"""Wyoming Conversation-only server backed by local `asm-llm`.

Speech-to-text and text-to-speech are intentionally NOT implemented here.
Use Home Assistant pipeline components:
  - Wyoming Whisper  (docker-compose service `whisper`, :10300)
  - Wyoming Piper    (docker-compose service `piper`,   :10200)
  - OpenWakeWord     (docker-compose service `openwakeword`, :10400)
This server advertises ONLY `handle` (Conversation); no Groq, no Edge-TTS,
no cloud OpenAI, no `audio_service` in the Wyoming pipeline.
"""
from __future__ import annotations

import asyncio

from wyoming.asr import Transcript
from wyoming.event import Event
from wyoming.handle import Handled
from wyoming.info import Attribution, Describe, HandleModel, HandleProgram, Info
from wyoming.server import AsyncEventHandler, AsyncServer

from app.services.ai_service import process_text_intent_stream


class WyomingAIHandler(AsyncEventHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            attr = Attribution(name="Trí Nguyễn", url="https://github.com/trinm2102")
            info = Info(
                asr=[],
                tts=[],
                handle=[
                    HandleProgram(
                        name="asm-llm-conversation",
                        description="Local llm.asm Qwen3 conversation; external Wyoming STT/TTS",
                        attribution=attr,
                        installed=True,
                        version="1.0",
                        supports_home_control=True,   # existing tools can call Home Assistant; host must enforce permissions
                        models=[
                            HandleModel(
                                name="qwen3-asm",
                                description="Local Qwen3 `.asmbin` via `asm-llm`",
                                attribution=attr,
                                installed=True,
                                version="1.0",
                                languages=["vi", "en"],
                            )
                        ],
                    )
                ],
            )
            await self.write_event(info.event())
            return True

        if Transcript.is_type(event.type):
            transcript = Transcript.from_event(event)
            text = transcript.text.strip()
            print("[Wyoming] Conversation transcript received.", flush=True)
            if text:
                await self.run_llm_conversation(text)
            return True

        # Compatibility with HA versions/routes that send `recognize`.
        if event.type == "recognize":
            text = str(event.data.get("text", "")).strip()
            print("[Wyoming] Conversation recognize received.", flush=True)
            if text:
                await self.run_llm_conversation(text)
            return True

        return True

    async def run_llm_conversation(self, text: str):
        full_response = ""
        try:
            async for chunk in process_text_intent_stream(text):
                full_response += chunk
            print("[Wyoming] Conversation response ready.", flush=True)
            await self.write_event(Handled(text=full_response).event())
        except Exception as e:
            print(f"[Wyoming] Conversation error: {type(e).__name__}: {e}", flush=True)
            await self.write_event(Handled(text="Xin lỗi, AI local đang bị kẹt.").event())


async def start_wyoming_server(host="0.0.0.0", port=10400):
    """Start Wyoming server; FastAPI passes port=10500. Default standalone uses 10400."""
    print(f"Khởi động Wyoming Conversation Server tại {host}:{port}...", flush=True)
    server = AsyncServer.from_uri(f"tcp://{host}:{port}")
    await server.run(WyomingAIHandler)


if __name__ == "__main__":
    asyncio.run(start_wyoming_server(port=10500))
