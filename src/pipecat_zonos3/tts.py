"""Pipecat service for the ZONOS3-Mini HTTP streaming API."""

import asyncio
import base64
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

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
    "controls",
    "steer_hold",
    "speaker_mode",
    "laci",
    "min_p",
    "repetition_window",
    "repetition_codebooks",
    "max_tokens",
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
        voice_audio: Reference clip path. Takes precedence over voice.
        controls: Steering doses keyed by control name.
        steer_hold: Final fraction of the hidden steering dose.
        speaker_mode: Use a speaker embedding or a reference prefix.
        speaking_rate: Rate conditioning in UTF-8 bytes per second.
        laci: Enable alignment-based regeneration when heads are available.
        min_p: Minimum sampling probability relative to the most likely token.
        repetition_window: Number of recent frames considered for repetition.
        repetition_codebooks: Number of codebooks subject to the repetition penalty.
        max_tokens: Maximum number of generated codec frames.
    """

    seed: int | None | NotGiven = NOT_GIVEN
    temperature: float | None | NotGiven = NOT_GIVEN
    top_k: int | None | NotGiven = NOT_GIVEN
    top_p: float | None | NotGiven = NOT_GIVEN
    repetition_penalty: float | None | NotGiven = NOT_GIVEN
    silence_prefill_frames: int | None | NotGiven = NOT_GIVEN
    start_immediately: bool | None | NotGiven = NOT_GIVEN
    voice_audio: str | Path | None | NotGiven = NOT_GIVEN
    controls: dict[str, float] | None | NotGiven = NOT_GIVEN
    steer_hold: float | None | NotGiven = NOT_GIVEN
    speaker_mode: Literal["embedding", "reference"] | None | NotGiven = NOT_GIVEN
    speaking_rate: float | None | NotGiven = NOT_GIVEN
    laci: bool | None | NotGiven = NOT_GIVEN
    min_p: float | None | NotGiven = NOT_GIVEN
    repetition_window: int | None | NotGiven = NOT_GIVEN
    repetition_codebooks: int | None | NotGiven = NOT_GIVEN
    max_tokens: int | None | NotGiven = NOT_GIVEN


def _reference_clip(path: Path) -> dict[str, str]:
    audio = path.read_bytes()
    if not audio:
        raise ValueError(f"ZONOS3 voice_audio file is empty: {path}")
    return {
        "speaker_audio_base64": base64.b64encode(audio).decode("ascii"),
        "speaker_audio_name": path.name,
    }


class _Zonos3TTSBase(TTSService):
    """Share request settings and native-rate audio handling."""

    Settings = Zonos3TTSSettings
    _settings: Settings

    def __init__(self, *, settings: Zonos3TTSSettings | None, model: str | None = None, **kwargs):
        defaults = self.Settings(
            model=model,
            voice=None,
            voice_audio=None,
            speaking_rate=None,
            **dict.fromkeys(_REQUEST_OPTIONS),
        )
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
        if fields.get("speaking_rate") is not None:
            options["condition_values"] = {"speaking_rate": fields["speaking_rate"]}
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
        access_token: str | None = None,
        aiohttp_session: aiohttp.ClientSession | None = None,
        settings: Zonos3TTSSettings | None = None,
        **kwargs,
    ):
        """Initialize the HTTP service.

        Args:
            base_url: Root URL of the ZONOS3 server.
            access_token: Optional bearer token for requests to the server.
            aiohttp_session: Optional caller-managed session.
            settings: Initial voice, language and generation settings.
            **kwargs: Additional arguments for Pipecat's TTSService.
        """
        super().__init__(settings=settings, **kwargs)
        self._base_url = base_url.rstrip("/")
        self._access_token = access_token
        self._session = aiohttp_session
        self._owns_session = aiohttp_session is None
        self._speakers: list[tuple[str, str]] | None = None
        self._speaker_lock = asyncio.Lock()
        self._session_id = uuid4().hex
        self._clip_ids: dict[Path, str] = {}

    async def cleanup(self):
        """Release a session created by the service."""
        try:
            await super().cleanup()
        finally:
            if self._owns_session and self._session is not None:
                await self._session.close()
                self._session = None

    def _request_kwargs(self, *, clone: bool = False) -> dict[str, Any]:
        headers = {}
        options = {"headers": headers, "raise_for_status": False}
        if self._access_token is not None:
            headers["Authorization"] = f"Bearer {self._access_token}"
            options["allow_redirects"] = False
        if clone:
            headers["X-TTS-Session-ID"] = self._session_id
        return options

    async def _check_response(
        self, response: aiohttp.ClientResponse, *, stale_id: str | None = None
    ) -> bool:
        if response.status != 200:
            limit = 512 + len((self._access_token or "").encode())
            try:
                body = await response.content.readexactly(limit)
            except asyncio.IncompleteReadError as exc:
                body = exc.partial
            missing = f"Unknown cached speaker id '{stale_id}'."
            if stale_id is not None and response.status == 400 and missing.encode() in body:
                return False
            excerpt = body.decode(response.charset or "utf-8", errors="replace")
            if self._access_token:
                excerpt = excerpt.replace(self._access_token, "[redacted]")
            excerpt = excerpt[:512]
            raise ValueError(f"ZONOS3 HTTP {response.status}: {excerpt}")
        return True

    async def _resolve_clip(
        self, session: aiohttp.ClientSession, clip: Path, *, stale_id: str | None = None
    ) -> str:
        async with self._speaker_lock:
            speaker_id = self._clip_ids.get(clip)
            if speaker_id is not None and speaker_id != stale_id:
                return speaker_id
            self._clip_ids.pop(clip, None)
            body = await asyncio.to_thread(_reference_clip, clip)
            async with session.post(
                f"{self._base_url}/v2/speakers", json=body, **self._request_kwargs(clone=True)
            ) as response:
                await self._check_response(response)
                speaker_id = (await response.json())["id"]
            if not isinstance(speaker_id, str) or not speaker_id:
                raise ValueError("ZONOS3 speaker upload returned an invalid ID")
            self._clip_ids[clip] = speaker_id
            return speaker_id

    async def _resolve_speaker(self, session: aiohttp.ClientSession, voice: str | None) -> str:
        async with self._speaker_lock:
            if self._speakers is None:
                async with session.get(
                    f"{self._base_url}/v2/speakers", **self._request_kwargs()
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
            settings = self._settings.given_fields()
            voice_audio = settings.get("voice_audio")
            clip = Path(voice_audio).expanduser().absolute() if voice_audio is not None else None
            if clip is None:
                speaker_id = await self._resolve_speaker(session, settings.get("voice"))
            else:
                speaker_id = await self._resolve_clip(session, clip)
            body["stream"] = True
            await self.start_tts_usage_metrics(text)
            for attempt in range(2):
                body["speaker_embedding_id"] = speaker_id
                async with session.post(
                    f"{self._base_url}/v2/generate",
                    json=body,
                    **self._request_kwargs(clone=clip is not None),
                ) as response:
                    stale_id = speaker_id if clip is not None and attempt == 0 else None
                    if await self._check_response(response, stale_id=stale_id):
                        async for frame in self._audio_frames(
                            self._pcm_chunks(response), context_id
                        ):
                            yield frame
                        return
                speaker_id = await self._resolve_clip(session, clip, stale_id=stale_id)
        except Exception as exc:
            if self._access_token:
                message = str(exc).replace(self._access_token, "[redacted]")
                yield ErrorFrame(error=f"ZONOS3 synthesis failed: {message}")
            else:
                yield ErrorFrame(error=f"ZONOS3 synthesis failed: {exc}", exception=exc)
        finally:
            await self.cancel_ttfb_metrics()
