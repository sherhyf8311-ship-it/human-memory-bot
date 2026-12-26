"""Voice-clone TTS (Bailian CosyVoice) for test groups.

The chat send path asks this module for an mp3 of the reply text; on any
failure it returns None and the caller falls back to plain text, so a TTS
outage can never silence her.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import aiohttp

from .voicefx import process_wav

log = logging.getLogger(__name__)

SYNTH_PATH = "/api/v1/services/audio/tts/SpeechSynthesizer"


def build_payload(
    model: str, voice_id: str, text: str, rate: float, fmt: str = "mp3"
) -> dict[str, Any]:
    """Request body for the speech-synthesis call.

    Note: this endpoint honours ``parameters.rate``; ``speech_rate`` (the
    documented name) is silently ignored, which is why the field is called
    rate here.
    """
    return {
        "model": model,
        "input": {"text": text, "voice": voice_id},
        "parameters": {"format": fmt, "rate": rate},
    }


def extract_audio_url(data: Any) -> str:
    """Pull the audio URL out of the synthesis response; "" when absent."""
    if not isinstance(data, dict):
        return ""
    output = data.get("output")
    if not isinstance(output, dict):
        return ""
    audio = output.get("audio")
    if not isinstance(audio, dict):
        return ""
    url = audio.get("url")
    return url if isinstance(url, str) else ""


class VoiceSynthesizer:
    """Thin async client for the voice-clone synthesis endpoint."""

    def __init__(self, settings: Any) -> None:
        self._settings = settings
        self._session: aiohttp.ClientSession | None = None

    def _session_get(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(
                total=max(20, self._settings.voice_request_timeout * 3)
            )
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

    async def synthesize(self, text: str) -> bytes | None:
        """Synthesize ``text`` to mp3 bytes, or None on any failure."""
        s = self._settings
        if not (text and s.voice_base_url and s.voice_id and s.bailian_api_key):
            return None
        url = s.voice_base_url.rstrip("/") + SYNTH_PATH
        headers = {
            "Authorization": f"Bearer {s.bailian_api_key}",
            "Content-Type": "application/json",
        }
        timeout = aiohttp.ClientTimeout(total=s.voice_request_timeout)
        # wav first so the F2-style post-processing can run; plain mp3 as a
        # fallback if the endpoint balks at wav.
        for fmt in ("wav", "mp3"):
            payload = build_payload(s.voice_model, s.voice_id, text, s.voice_rate, fmt)
            try:
                session = self._session_get()
                async with session.post(
                    url, json=payload, headers=headers, timeout=timeout
                ) as resp:
                    data = await resp.json(content_type=None)
                audio_url = extract_audio_url(data)
                if not audio_url:
                    log.warning(
                        "voice synth (%s): no audio url: %s", fmt, str(data)[:200]
                    )
                    continue
                async with session.get(audio_url, timeout=timeout) as resp:
                    if resp.status != 200:
                        log.warning(
                            "voice synth (%s): download status %s", fmt, resp.status
                        )
                        continue
                    raw = await resp.read()
                if fmt == "wav":
                    processed = process_wav(raw)
                    return processed or raw
                return raw
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("voice synth (%s) failed: %s", fmt, str(exc)[:200])
                continue
        return None

    def can_speak(self) -> bool:
        """True when the voice endpoint is usable at all, regardless of
        which groups have random voice enabled."""
        s = self._settings
        return bool(s.voice_enabled and s.voice_id and s.voice_base_url)
