"""Exercise local streaming and cancellation without loading ZONOS3 or PyTorch."""

import asyncio
import base64
import io
import struct
import sys
import threading
import types

import numpy as np
import pytest
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameDirection
from pipecat.tests.utils import run_test

from pipecat_zonos3 import Zonos3LocalTTSService, local

_PARAMS = PipelineParams(audio_out_sample_rate=44100)


@pytest.fixture
def fake_runtime(monkeypatch, tmp_path):
    """Inject a synthesis function and record how many times its runtime is loaded."""

    def install(synthesize):
        loaded = []
        lm, assets = object(), object()

        def load(model, device, dtype):
            loaded.append((model, device, dtype))
            return lm, assets, synthesize, threading.Lock()

        monkeypatch.setattr(local, "_load_runtime", load)
        return str(tmp_path / "checkpoint"), loaded, lm, assets

    return install


@pytest.mark.parametrize("explicit_path", [False, True])
async def test_local_stream_and_share_model(fake_runtime, tmp_path, explicit_path):
    """Pass the chosen embedding and generation settings to the reference synthesizer."""
    calls = []

    def synthesize(lm, request, *, assets, on_audio):
        calls.append((lm, request, assets))
        on_audio(np.array([-0.5], dtype=np.float32))
        on_audio(np.array([0, 2], dtype=np.float32))

    model, loaded, lm, assets = fake_runtime(synthesize)
    embedding = np.zeros(192, dtype=np.float32)
    path = tmp_path / "Example.embedding.npy"
    np.save(path, embedding)
    for text in ("One.", "Two."):
        tts = Zonos3LocalTTSService(
            model=model,
            voices_dir=tmp_path,
            dtype="float32",
            settings=Zonos3LocalTTSService.Settings(
                voice=str(path) if explicit_path else "Example", language="ar", top_k=30
            ),
        )
        downstream, upstream = await run_test(
            tts, frames_to_send=[TTSSpeakFrame(text)], pipeline_params=_PARAMS
        )
        assert not [frame for frame in upstream if isinstance(frame, ErrorFrame)]
        audio = [frame for frame in downstream if isinstance(frame, TTSAudioRawFrame)]
        assert len(audio) == 2
        assert all(frame.sample_rate == 44100 for frame in audio)
        assert b"".join(frame.audio for frame in audio) == struct.pack("<3h", -16383, 0, 32767)
        got_lm, request, got_assets = calls[-1]
        assert got_lm is lm and got_assets is assets
        encoded = request.pop("speaker_embedding_base64")
        np.testing.assert_array_equal(np.load(io.BytesIO(base64.b64decode(encoded))), embedding)
        assert request == {"text": text, "language": "ar", "topk": 30}
    assert loaded == [(model, "cpu", "float32")]


async def test_local_reference_checkpoint_sends_codec_codes(fake_runtime, tmp_path, monkeypatch):
    """Reference checkpoints take the preset's codec codes instead of an embedding."""
    requests = []

    def synthesize(lm, request, *, assets, on_audio):
        requests.append(request)
        on_audio(np.array([0.5], dtype=np.float32))

    model, _, _, _ = fake_runtime(synthesize)
    lm = types.SimpleNamespace(config=types.SimpleNamespace(speaker_reference_prefix_enabled=True))
    monkeypatch.setattr(
        local, "_load_runtime", lambda *args: (lm, object(), synthesize, threading.Lock())
    )
    codes = np.arange(20, dtype=np.int32).reshape(2, 10)
    np.save(tmp_path / "Example.codes.npy", codes)
    tts = Zonos3LocalTTSService(
        model=model, voices_dir=tmp_path, settings=Zonos3LocalTTSService.Settings(voice="Example")
    )
    _, upstream = await run_test(
        tts, frames_to_send=[TTSSpeakFrame("Hi.")], pipeline_params=_PARAMS
    )
    assert not [frame for frame in upstream if isinstance(frame, ErrorFrame)]
    assert requests[0]["speaker_reference_codes"] == codes.tolist()
    assert "speaker_embedding_base64" not in requests[0]


async def test_local_interruption(fake_runtime):
    """Stop the worker at its next audio callback and discard subsequent audio."""
    release = threading.Event()
    stopped = threading.Event()

    def synthesize(lm, request, *, assets, on_audio):
        on_audio(np.array([0.25], dtype=np.float32))
        if not release.wait(timeout=3):
            raise TimeoutError("The pipeline did not receive the interruption")
        try:
            on_audio(np.array([0.75], dtype=np.float32))
        except local._SynthesisInterrupted:
            stopped.set()
            raise

    class InterruptOnAudio(Zonos3LocalTTSService):
        async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
            await super().push_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame):
                await self.pipeline_worker.queue_frame(InterruptionFrame())
            if isinstance(frame, InterruptionFrame):
                release.set()
                await self.pipeline_worker.queue_frame(EndFrame())

    model, _, _, _ = fake_runtime(synthesize)
    downstream, upstream = await asyncio.wait_for(
        run_test(
            InterruptOnAudio(model=model),
            frames_to_send=[TTSSpeakFrame("Interrupt me.")],
            pipeline_params=_PARAMS,
            send_end_frame=False,
        ),
        timeout=5,
    )
    assert await asyncio.to_thread(stopped.wait, 2)
    assert not [frame for frame in upstream if isinstance(frame, ErrorFrame)]
    assert sum(isinstance(frame, TTSAudioRawFrame) for frame in downstream) == 1


async def test_local_error(fake_runtime):
    """Surface worker exceptions as upstream error frames."""

    def synthesize(lm, request, *, assets, on_audio):
        raise ValueError("fake synthesis failure")

    model, _, _, _ = fake_runtime(synthesize)
    _, upstream = await run_test(
        Zonos3LocalTTSService(model=model), frames_to_send=[TTSSpeakFrame("Hello.")]
    )
    [error] = [frame for frame in upstream if isinstance(frame, ErrorFrame) and frame.exception]
    assert "fake synthesis failure" in error.error


async def test_local_preload_loads_once_before_start(fake_runtime):
    """Load the runtime ahead of the pipeline so start reuses it."""
    model, loaded, _, _ = fake_runtime(lambda *args, **kwargs: None)
    first = Zonos3LocalTTSService(model=model)
    await first.preload()
    assert len(loaded) == 1
    await run_test(Zonos3LocalTTSService(model=model), frames_to_send=[])
    assert len(loaded) == 1


@pytest.mark.parametrize("release_model", [True, False])
def test_load_runtime_follows_reference_cli(monkeypatch, release_model):
    """Add the release text rows to the release checkpoint only, and load the codec decoder up front."""
    events = []

    def module(name, **attributes):
        value = types.ModuleType(name)
        vars(value).update(attributes)
        monkeypatch.setitem(sys.modules, name, value)
        return value

    class FakeLM:
        device = "fake-device"
        config = types.SimpleNamespace(audio_codec="fake-codec")

        def append_text_rows(self, rows):
            events.append(("rows", rows))

    class FakeAssets:
        def decoder(self, codec, device):
            events.append(("decoder", codec, device))

    lm = FakeLM()
    release = module("zonos3.utils.release", RELEASE_LM="hf://fake/lm", RELEASE_TEXT_ROWS="rows.pt")
    module("torch", float32="float32", dtype=str, device=lambda name: ("device", name))
    module("zonos3")
    module("zonos3.models")
    module("zonos3.models.text_extra", TextExtraRows=types.SimpleNamespace(load=lambda path: path))
    module("zonos3.reference")
    module(
        "zonos3.reference.lm",
        Zonos3LM=types.SimpleNamespace(load=lambda model, device, dtype: lm),
    )
    module(
        "zonos3.reference.synth",
        ReferenceAssets=types.SimpleNamespace(load=FakeAssets),
        synthesize=print,
    )
    module("zonos3.utils", release=release)

    got_lm, assets, synthesize, _ = local._load_runtime(
        "hf://fake/lm" if release_model else "/checkpoint", "cuda", None
    )

    assert got_lm is lm and isinstance(assets, FakeAssets) and synthesize is print
    assert events == [
        *([("rows", "rows.pt")] if release_model else []),
        ("decoder", "fake-codec", ("device", "fake-device")),
    ]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"controls": {"mood.valence": 3.2}}, "controls require a steering bundle"),
        ({"steer_hold": 0.5}, "steer_hold below 1 requires a steering bundle"),
        ({"laci": True}, "laci=True requires alignment heads"),
    ],
)
async def test_local_unavailable_assets(fake_runtime, options, message):
    """Report unsupported options before calling the runtime."""
    calls = []
    model, _, _, _ = fake_runtime(lambda *args, **kwargs: calls.append(args))
    tts = Zonos3LocalTTSService(
        model=model,
        settings=Zonos3LocalTTSService.Settings(**options),
        stop_frame_timeout_s=0.1,
    )
    _, upstream = await run_test(tts, frames_to_send=[TTSSpeakFrame("Hello.")])
    assert any(isinstance(frame, ErrorFrame) and message in frame.error for frame in upstream)
    assert not calls


async def test_local_inline_clip_and_sampling(fake_runtime, tmp_path):
    """Send the clip and the supported settings directly to the reference synthesizer."""
    requests = []

    def synthesize(lm, request, *, assets, on_audio):
        requests.append(request)
        on_audio(np.array([0.5], dtype=np.float32))

    model, _, _, _ = fake_runtime(synthesize)
    clip = tmp_path / "voice.wav"
    clip.write_bytes(b"clip")
    settings = Zonos3LocalTTSService.Settings(
        voice="Missing preset",
        voice_audio=clip,
        speaker_mode="embedding",
        speaking_rate=22,
        min_p=0.05,
        repetition_window=10,
        repetition_codebooks=2,
        max_tokens=120,
        laci=False,
        steer_hold=1,
    )
    _, upstream = await run_test(
        Zonos3LocalTTSService(model=model, settings=settings),
        frames_to_send=[TTSSpeakFrame("Hello.")],
        pipeline_params=_PARAMS,
    )
    assert not [frame for frame in upstream if isinstance(frame, ErrorFrame)]
    assert requests == [
        {
            "text": "Hello.",
            "speaker_audio_base64": "Y2xpcA==",
            "speaker_audio_name": "voice.wav",
            "speaker_mode": "embedding",
            "condition_values": {"speaking_rate": 22},
            "min_p": 0.05,
            "repetition_window": 10,
            "repetition_codebooks": 2,
            "max_tokens": 120,
            "laci": False,
            "steer_hold": 1,
        }
    ]
