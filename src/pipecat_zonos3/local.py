"""In-process text-to-speech using the optional ZONOS3 reference runtime."""

import asyncio
import base64
import threading
from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
from pipecat.frames.frames import CancelFrame, ErrorFrame, Frame, StartFrame
from pipecat.utils.models import load_shared_model
from pipecat.utils.tracing.service_decorators import traced_tts

from pipecat_zonos3._audio import _pcm16
from pipecat_zonos3.tts import Zonos3TTSSettings, _reference_clip, _Zonos3TTSBase

_RELEASE_MODEL = "hf://Zyphra/ZONOS3-Mini/lm/zonos3_mini"


class _SynthesisInterrupted(Exception):
    """Unwind the reference synthesizer when the audio context stops."""


def _load_runtime(model: str, device: str, dtype: Any):
    try:
        import torch
        from zonos3.models.text_extra import TextExtraRows
        from zonos3.reference.lm import Zonos3LM
        from zonos3.reference.synth import ReferenceAssets, synthesize
        from zonos3.utils import release
    except ImportError as exc:
        raise ImportError(
            "Zonos3LocalTTSService requires Python 3.12+ and the Zyphra zonos3 runtime. "
            'Install it with pip install "git+https://github.com/Zyphra/ZONOS3-Mini.git'
            '#subdirectory=model".'
        ) from exc

    dtype = torch.float32 if dtype is None else dtype
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype, None)
        if not isinstance(dtype, torch.dtype):
            raise ValueError("dtype must name a PyTorch dtype, such as float32 or bfloat16")
    lm = Zonos3LM.load(model, device=device, dtype=dtype)
    if model == release.RELEASE_LM:
        # Like `python -m zonos3.reference`, add the release phoneme, start and pause rows.
        lm.append_text_rows(TextExtraRows.load(release.RELEASE_TEXT_ROWS))
    assets = ReferenceAssets.load()
    # The codec decoder otherwise loads inside the first request, which takes over a minute.
    assets.decoder(lm.config.audio_codec, torch.device(lm.device))
    return lm, assets, synthesize, threading.Lock()


class Zonos3LocalTTSService(_Zonos3TTSBase):
    """Stream audio from Zyphra's optional in-process reference synthesizer."""

    def __init__(
        self,
        *,
        model: str | Path = _RELEASE_MODEL,
        device: str = "cpu",
        dtype: Any = None,
        voices_dir: str | Path = "assets/default_voices",
        settings: Zonos3TTSSettings | None = None,
        **kwargs,
    ):
        """Initialize the local service.

        Args:
            model: Local checkpoint directory or Hugging Face checkpoint URI.
            device: PyTorch device on which to load the model.
            dtype: PyTorch dtype or its name. Defaults to float32.
            voices_dir: Directory of presets named <voice>.codes.npy (reference checkpoints,
                such as ZONOS3-Mini) or <voice>.embedding.npy (embedding checkpoints).
            settings: Initial voice, language and generation settings.
            **kwargs: Additional arguments for Pipecat's TTSService.
        """
        super().__init__(model=str(model), settings=settings, **kwargs)
        self._model_source = str(model)
        self._device = device
        self._dtype = dtype
        self._voices_dir = Path(voices_dir)
        self._runtime = None
        self._stops: dict[str, threading.Event] = {}

    async def preload(self):
        """Load the shared model and assets, downloading them on first use.

        The first load can outlast Pipecat's pipeline start timeout. Await this before
        running the pipeline so `start` finds the model already loaded.
        """
        key = (Zonos3LocalTTSService, self._model_source, self._device, self._dtype)
        self._runtime = await load_shared_model(
            key, lambda: _load_runtime(self._model_source, self._device, self._dtype)
        )

    async def start(self, frame: StartFrame):
        """Load the shared model and assets before accepting synthesis requests."""
        await self.preload()
        await super().start(frame)

    async def on_audio_context_interrupted(self, context_id: str):
        """Signal the worker to unwind on its next audio callback."""
        await super().on_audio_context_interrupted(context_id)
        if stop := self._stops.get(context_id):
            stop.set()

    def _stop_workers(self):
        for stop in self._stops.values():
            stop.set()

    async def cancel(self, frame: CancelFrame):
        """Signal active workers when the pipeline is cancelled."""
        self._stop_workers()
        await super().cancel(frame)

    async def cleanup(self):
        """Signal any remaining workers before processor teardown."""
        self._stop_workers()
        await super().cleanup()

    def _speaker(self, voice: str, reference: bool, mode: str | None) -> dict[str, Any]:
        path = Path(voice).expanduser()
        if path.suffix != ".npy":
            if path.name != voice or not voice:
                raise ValueError("Use a preset name or a path ending in .npy for the local voice")
            reference = reference if mode is None else mode == "reference"
            kind = "codes" if reference else "embedding"
            path = self._voices_dir / f"{voice}.{kind}.npy"
        if path.name.endswith(".codes.npy"):
            if mode == "embedding":
                raise ValueError("A .codes.npy voice requires speaker_mode='reference'")
            return {"speaker_reference_codes": np.load(path).tolist()}
        return {"speaker_embedding_base64": base64.b64encode(path.read_bytes()).decode("ascii")}

    async def _pcm_chunks(
        self,
        request: dict[str, Any],
        voice: str | None,
        voice_audio: str | Path | None,
        stop: threading.Event,
    ) -> AsyncIterator[bytes]:
        if self._runtime is None:
            raise RuntimeError("Start the ZONOS3 local service before requesting synthesis")
        lm, assets, synthesize, lock = self._runtime
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[bytes | None] = asyncio.Queue()

        def on_audio(pcm: np.ndarray):
            if stop.is_set():
                raise _SynthesisInterrupted
            if pcm.size:
                loop.call_soon_threadsafe(queue.put_nowait, _pcm16(pcm))

        def produce() -> Exception | None:
            try:
                # The shared model and its lazy assets are accessed by one request at a time.
                with lock:
                    if stop.is_set():
                        return None
                    if voice_audio is not None:
                        request.update(_reference_clip(Path(voice_audio).expanduser()))
                    elif voice is not None:
                        # Reference checkpoints take codec codes; others take a speaker embedding.
                        config = getattr(lm, "config", None)
                        reference = bool(getattr(config, "speaker_reference_prefix_enabled", False))
                        request.update(self._speaker(voice, reference, request.get("speaker_mode")))
                    synthesize(lm, request, assets=assets, on_audio=on_audio)
            except _SynthesisInterrupted:
                pass
            except Exception as exc:
                return exc
            return None

        worker = loop.run_in_executor(None, produce)
        worker.add_done_callback(lambda _: queue.put_nowait(None))
        while not stop.is_set():
            chunk = await queue.get()
            if chunk is None:
                error = worker.result()
                if error is not None and not stop.is_set():
                    raise error
                break
            if not stop.is_set():
                yield chunk

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Yield streaming speech or an error from the reference runtime."""
        stop = threading.Event()
        self._stops[context_id] = stop
        try:
            await self.start_tts_usage_metrics(text)
            fields = self._settings.given_fields()
            request = self._request(text)
            if request.get("controls"):
                raise ValueError(
                    "controls require a steering bundle, which the local service does not load"
                )
            if request.get("steer_hold", 1) < 1:
                raise ValueError("steer_hold below 1 requires a steering bundle with steer_release")
            if request.get("laci"):
                raise ValueError(
                    "laci=True requires alignment heads, which the local service does not load"
                )
            audio = self._pcm_chunks(request, fields.get("voice"), fields.get("voice_audio"), stop)
            async for frame in self._audio_frames(audio, context_id):
                yield frame
        except Exception as exc:
            yield ErrorFrame(error=f"ZONOS3 local synthesis failed: {exc}", exception=exc)
        finally:
            stop.set()
            self._stops.pop(context_id, None)
            await self.cancel_ttfb_metrics()
