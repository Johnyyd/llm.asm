"""Local audio via Wyoming services (Whisper STT + Piper TTS); no cloud APIs.

`transcribe_audio` accepts browser/ESP32 audio that PyDub+FFmpeg can read.
Output of `synthesize_speech` is WAV bytes; Wyoming PCM `width`, `rate`,
`channels` are preserved inside WAV (not re-encoded to MP3).
The original websocket caller receives WAV instead of cloud Edge-TTS MP3.
"""
from __future__ import annotations

import asyncio
import io
import os
import wave
from typing import Any

from pydub import AudioSegment
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncClient
from wyoming.tts import Synthesize

from app.core.config import settings

WYOMING_STT_URI = os.environ.get("WYOMING_STT_URI", settings.WYOMING_STT_URI)
WYOMING_TTS_URI = os.environ.get("WYOMING_TTS_URI", settings.WYOMING_TTS_URI)
WYOMING_TIMEOUT = max(1, int(os.environ.get("WYOMING_TIMEOUT", str(settings.WYOMING_TIMEOUT))))


def _to_pcm_16k_mono(audio_data: bytes) -> bytes:
    audio_segment = AudioSegment.from_file(io.BytesIO(audio_data))
    audio_segment = audio_segment.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    return audio_segment.raw_data


def _wav_bytes(pcm: bytes, rate: int, width: int, channels: int) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setframerate(rate)
        wav.setsampwidth(width)
        wav.setnchannels(channels)
        wav.writeframes(pcm)
    return out.getvalue()


async def transcribe_audio(audio_data: bytes) -> str:
    """STT through local Wyoming ASR (e.g. `wyoming-whisper` on :10300)."""
    try:
        pcm = await asyncio.to_thread(_to_pcm_16k_mono, audio_data)
        if not pcm:
            return ""

        async def _transcribe() -> str:
            async with AsyncClient.from_uri(WYOMING_STT_URI) as client:
                await client.write_event(Transcribe(language="vi").event())
                await client.write_event(AudioStart(rate=16000, width=2, channels=1).event())
                chunk_size = 1600  # 100 ms at 16 kHz, 16-bit mono
                for i in range(0, len(pcm), chunk_size):
                    await client.write_event(AudioChunk(
                        rate=16000, width=2, channels=1, audio=pcm[i:i + chunk_size]
                    ).event())
                await client.write_event(AudioStop().event())
                while (event := await client.read_event()) is not None:
                    if Transcript.is_type(event.type):
                        return Transcript.from_event(event).text.strip()
                raise RuntimeError("Wyoming ASR closed before transcript")

        text = await asyncio.wait_for(_transcribe(), timeout=WYOMING_TIMEOUT)
        if not text:
            return ""

        # Keep lightweight hallucination filtering from the previous implementation.
        hallucinations = [
            "hãy subscribe", "đăng ký kênh", "cảm ơn các bạn", "hẹn gặp lại",
            "chúc các bạn", "theo dõi kênh", "video tiếp theo", "xin chào các bạn",
            "cảm ơn quý vị", "đừng quên like", "nhà tài liệu", "tài liệu của tài liệu",
            "không có tài năng", "amara.org", "phụ đề được thực hiện",
        ]
        text_lower = text.lower().strip()
        if text_lower in ["tại sao?", "tại sao", "tại sao.", "tại sao!"]:
            return ""
        for phrase in hallucinations:
            if phrase in text_lower:
                return ""
        return text
    except Exception as e:
        print(f"Lỗi STT Wyoming: {type(e).__name__}: {e}", flush=True)
        return ""


async def synthesize_speech(text: str) -> bytes:
    """TTS through local Wyoming TTS (e.g. `wyoming-piper` on :10200); returns WAV."""
    if not text.strip():
        return b""
    try:
        async def _synthesize() -> bytes:
            async with AsyncClient.from_uri(WYOMING_TTS_URI) as client:
                await client.write_event(Synthesize(text=text).event())
                pcm = bytearray()
                rate = 16000
                width = 2
                channels = 1
                while (event := await client.read_event()) is not None:
                    if AudioStart.is_type(event.type):
                        start = AudioStart.from_event(event)
                        rate = start.rate
                        width = start.width
                        channels = start.channels
                    elif AudioChunk.is_type(event.type):
                        pcm.extend(AudioChunk.from_event(event).audio)
                    elif AudioStop.is_type(event.type):
                        return _wav_bytes(bytes(pcm), rate, width, channels)
                raise RuntimeError("Wyoming TTS closed before audio-stop")

        return await asyncio.wait_for(_synthesize(), timeout=WYOMING_TIMEOUT)
    except Exception as e:
        print(f"Lỗi TTS Wyoming: {type(e).__name__}: {e}", flush=True)
        return b""
