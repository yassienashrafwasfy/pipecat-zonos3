"""Pipecat service for the ZONOS3-Mini HTTP streaming API."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass
from typing import Any

import aiohttp
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import NOT_GIVEN, NotGiven

from pipecat_zonos3._audio import SAMPLE_RATE, _Float32PCMStream
from pipecat_zonos3.languages import _zonos_language

_REQUEST_OPTIONS = (
    "language",
    "seed",
    "temperature",
    "top_k",
    "top_p",
    "repetition_penalty",
    "silence_prefill_frames",
    "start_immediately",
)


@dataclass
class Zonos3TTSSettings(TTSSettings):
    """Runtime settings shared by both ZONOS3 services.

    Parameters:
        voice: Speaker ID or label substring for HTTP, voice preset or .npy path for local.
        language: Pipecat language or ZONOS3 language code.
        seed: Sampling seed.
        temperature: Sampling temperature.
        top_k: Maximum number of candidates for top-k sampling.
        top_p: Probability threshold for nucleus sampling.
        repetition_penalty: Penalty for repeating recent tokens.
        silence_prefill_frames: Number of codec silence frames to prefill.
        start_immediately: Request the checkpoint's start marker.
    """

    seed: int | None | NotGiven = NOT_GIVEN
    temperature: float | None | NotGiven = NOT_GIVEN
    top_k: int | None | NotGiven = NOT_GIVEN
    top_p: float | None | NotGiven = NOT_GIVEN
    repetition_penalty: float | None | NotGiven = NOT_GIVEN
    silence_prefill_frames: int | None | NotGiven = NOT_GIVEN
    start_immediately: bool | None | NotGiven = NOT_GIVEN


class _Zonos3TTSBase(TTSService):
    """Share request settings and native-rate audio handling."""

    Settings = Zonos3TTSSettings
    _settings: Settings

    def __init__(self, *, settings: Zonos3TTSSettings | None, model: str | None = None, **kwargs):
        defaults = self.Settings(model=model, voice=None, **dict.fromkeys(_REQUEST_OPTIONS))
        if settings is not None:
            defaults.apply_update(settings)
        super().__init__(settings=defaults, push_start_frame=True, push_stop_frames=True, **kwargs)

    def can_generate_metrics(self) -> bool:
        """Return whether the service reports TTS metrics."""
        return True

    def language_to_service_language(self, language: Language) -> str:
        """Convert a Pipecat language to a ZONOS3 language code."""
        return _zonos_language(language)

    def _request(self, text: str) -> dict[str, Any]:
        fields = self._settings.given_fields()
        options = {
            ("topk" if name == "top_k" else name): fields[name]
            for name in _REQUEST_OPTIONS
            if fields.get(name) is not None
        }
        return {"text": text, **options}

    async def _audio_frames(
        self, audio: AsyncIterator[bytes], context_id: str
    ) -> AsyncGenerator[TTSAudioRawFrame, None]:
        first = True
        async for frame in self._stream_audio_frames_from_iterator(
            audio, in_sample_rate=SAMPLE_RATE, context_id=context_id
        ):
            if first:
                await self.stop_ttfb_metrics()
                first = False
            yield frame


class Zonos3TTSService(_Zonos3TTSBase):
    """Stream speech from a Zyphra ZONOS3 server (ggml, sgl or mlx)."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:1919",
        aiohttp_session: aiohttp.ClientSession | None = None,
        settings: Zonos3TTSSettings | None = None,
        **kwargs,
    ):
        """Initialize the HTTP service.

        Args:
            base_url: Root URL of the ZONOS3 server.
            aiohttp_session: Optional caller-managed session.
            settings: Initial voice, language and generation settings.
            **kwargs: Additional arguments for Pipecat's TTSService.
        """
        super().__init__(settings=settings, **kwargs)
        self._base_url = base_url.rstrip("/")
        self._session = aiohttp_session
        self._owns_session = aiohttp_session is None
        self._speakers: list[tuple[str, str]] | None = None
        self._speaker_lock = asyncio.Lock()

    async def cleanup(self):
        """Release a session created by the service."""
        try:
            await super().cleanup()
        finally:
            if self._owns_session and self._session is not None:
                await self._session.close()
                self._session = None

    @staticmethod
    async def _check_response(response: aiohttp.ClientResponse):
        if response.status != 200:
            body = await response.content.read(512)
            excerpt = body.decode(response.charset or "utf-8", errors="replace")
            raise ValueError(f"ZONOS3 HTTP {response.status}: {excerpt}")

    async def _resolve_speaker(self, session: aiohttp.ClientSession, voice: str | None) -> str:
        async with self._speaker_lock:
            if self._speakers is None:
                async with session.get(
                    f"{self._base_url}/v2/speakers", raise_for_status=False
                ) as response:
                    await self._check_response(response)
                    data = await response.json()
                    self._speakers = [(item["id"], item["label"]) for item in data["speakers"]]

        if voice is None and self._speakers:
            return self._speakers[0][0]
        if voice is not None:
            for speaker_id, _ in self._speakers:
                if speaker_id == voice:
                    return speaker_id
            for speaker_id, label in self._speakers:
                if voice and voice.casefold() in label.casefold():
                    return speaker_id
        available = ", ".join(label for _, label in self._speakers) or "(none)"
        raise ValueError(f"Unknown ZONOS3 voice {voice!r}. Available voices: {available}")

    async def _pcm_chunks(self, response: aiohttp.ClientResponse) -> AsyncIterator[bytes]:
        converter = _Float32PCMStream()
        async for chunk in response.content.iter_chunked(8192):
            pcm = converter.convert(chunk)
            if pcm:
                yield pcm
        converter.finish()

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Request speech and yield audio or an error for the given context."""
        try:
            if self._session is None:
                self._session = aiohttp.ClientSession()
            session = self._session
            body = self._request(text)
            voice = self._settings.given_fields().get("voice")
            speaker_id = await self._resolve_speaker(session, voice)
            body.update(stream=True, speaker_embedding_id=speaker_id)
            await self.start_tts_usage_metrics(text)
            async with session.post(
                f"{self._base_url}/v2/generate", json=body, raise_for_status=False
            ) as response:
                await self._check_response(response)
                async for frame in self._audio_frames(self._pcm_chunks(response), context_id):
                    yield frame
        except Exception as exc:
            yield ErrorFrame(error=f"ZONOS3 synthesis failed: {exc}", exception=exc)
        finally:
            await self.cancel_ttfb_metrics()
