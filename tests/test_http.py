"""Integration tests for the ZONOS3 HTTP service using an aiohttp server."""

import asyncio
import socket
import struct

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameDirection
from pipecat.tests.utils import run_test
from pipecat.transcriptions.language import Language

from pipecat_zonos3 import Zonos3TTSService

_RAW = struct.pack("<5f", -1.25, -0.5, 0, 0.5, 1.25)
_PCM = struct.pack("<5h", -32767, -16383, 0, 16383, 32767)


def _speaker(speaker_id, label):
    return {
        "id": speaker_id,
        "label": label,
        "source_type": "embedding",
        "scope": "default",
        "is_default": True,
        "original_name": None,
        "created_at": 0,
        "has_preview": True,
        "speaker_modes": ["embedding"],
        "embedding_dim": 192,
        "transcript": None,
        "disabled_controls": [],
    }


@pytest.fixture
async def backend():
    """Serve the OpenAPI speaker shape and stream samples in odd chunks."""
    requests = []
    disconnected = asyncio.Event()
    speaker_requests = []
    uploads = []
    headers = []
    voices = {}

    async def upload(request):
        session_id = request.headers["X-TTS-Session-ID"]
        headers.append(dict(request.headers))
        body = await request.json()
        uploads.append(body)
        if body["speaker_audio_name"] == "bad.wav":
            return web.json_response({"detail": "Invalid reference audio"}, status=400)
        speaker_id = f"clip-{len(uploads)}"
        voices[speaker_id] = session_id
        return web.json_response({"id": speaker_id})

    async def speakers(request):
        headers.append(dict(request.headers))
        speaker_requests.append(request.path)
        return web.json_response(
            {"speakers": [_speaker("v1", "American Female"), _speaker("v2", "British Male")]}
        )

    async def generate(request):
        body = await request.json()
        requests.append(body)
        headers.append(dict(request.headers))
        speaker_id = body["speaker_embedding_id"]
        if body["text"] == "Echo token.":
            return web.Response(status=400, text=request.headers["Authorization"])
        if body["text"] == "Restart." or (body["text"] == "Expired." and speaker_id == "clip-1"):
            voices.clear()
        if speaker_id.startswith("clip-") and (
            speaker_id not in voices
            or voices[speaker_id] != request.headers.get("X-TTS-Session-ID")
        ):
            return web.json_response(
                {"detail": f"Unknown cached speaker id '{speaker_id}'."}, status=400
            )
        if body["text"] == "Bad request.":
            return web.Response(status=400, text="Invalid generation options")
        response = web.StreamResponse(headers={"Content-Type": "application/octet-stream"})
        await response.prepare(request)
        if body["text"] == "Interrupt me.":
            await response.write(_RAW[:4])
            transport = request.transport
            try:
                while transport is not None and not transport.is_closing():
                    await asyncio.sleep(0.005)
            finally:
                disconnected.set()
            return response

        for pos in range(0, len(_RAW), 3):
            await response.write(_RAW[pos : pos + 3])
            await asyncio.sleep(0.001)
        return response

    app = web.Application()
    app.router.add_get("/v2/speakers", speakers)
    app.router.add_post("/v2/generate", generate)
    app.router.add_post("/v2/speakers", upload)
    async with TestServer(app) as server:
        yield str(server.make_url("/")), requests, speaker_requests, disconnected, uploads, headers


async def test_stream_and_update_settings(backend):
    """Send settings deltas through Pipecat and keep speaker discovery cached."""
    url, requests, speaker_requests, _, _, headers = backend
    tts = Zonos3TTSService(
        base_url=url,
        settings=Zonos3TTSService.Settings(
            voice="bRiTiSh",
            language=Language.EN_GB,
            seed=0,
            temperature=0.6,
            top_k=18,
            top_p=0.8,
            repetition_penalty=2.5,
            silence_prefill_frames=0,
            start_immediately=False,
        ),
    )
    downstream, upstream = await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame("First sentence."),
            TTSUpdateSettingsFrame(
                delta=Zonos3TTSService.Settings(
                    voice="v1", language="pt_br", temperature=None, top_p=None
                )
            ),
            TTSSpeakFrame("Second sentence."),
        ],
        pipeline_params=PipelineParams(audio_out_sample_rate=44100),
    )

    assert not [frame for frame in upstream if isinstance(frame, ErrorFrame)]
    audio = [frame for frame in downstream if isinstance(frame, TTSAudioRawFrame)]
    assert len(audio) > 2
    assert b"".join(frame.audio for frame in audio) == _PCM * 2
    assert all(frame.sample_rate == 44100 and frame.num_channels == 1 for frame in audio)
    lifecycle = [
        type(frame) for frame in downstream if isinstance(frame, (TTSStartedFrame, TTSStoppedFrame))
    ]
    assert lifecycle == [TTSStartedFrame, TTSStoppedFrame] * 2
    assert all("Authorization" not in header for header in headers)
    assert speaker_requests == ["/v2/speakers"]
    assert requests == [
        {
            "text": "First sentence.",
            "language": "en_gb",
            "stream": True,
            "speaker_embedding_id": "v2",
            "seed": 0,
            "temperature": 0.6,
            "topk": 18,
            "top_p": 0.8,
            "repetition_penalty": 2.5,
            "silence_prefill_frames": 0,
            "start_immediately": False,
        },
        {
            "text": "Second sentence.",
            "language": "pt_br",
            "stream": True,
            "speaker_embedding_id": "v1",
            "seed": 0,
            "topk": 18,
            "repetition_penalty": 2.5,
            "silence_prefill_frames": 0,
            "start_immediately": False,
        },
    ]
    assert tts._session is None


async def test_http_400_and_default_voice(backend):
    """Use the first speaker and surface a bounded server error upstream."""
    url, requests, _, _, _, _ = backend
    async with aiohttp.ClientSession(raise_for_status=True) as session:
        _, upstream = await run_test(
            Zonos3TTSService(base_url=url, aiohttp_session=session),
            frames_to_send=[TTSSpeakFrame("Bad request.")],
        )
        assert not session.closed
    [error] = [frame for frame in upstream if isinstance(frame, ErrorFrame) and frame.exception]
    assert "400" in error.error
    assert "Invalid generation options" in error.error
    assert requests == [{"text": "Bad request.", "stream": True, "speaker_embedding_id": "v1"}]


async def test_unknown_voice(backend):
    """Include available speaker labels in the error before trying synthesis."""
    url, requests, _, _, _, _ = backend
    _, upstream = await run_test(
        Zonos3TTSService(base_url=url, settings=Zonos3TTSService.Settings(voice="Missing")),
        frames_to_send=[TTSSpeakFrame("Hello.")],
    )
    [error] = [frame for frame in upstream if isinstance(frame, ErrorFrame) and frame.exception]
    assert all(name in error.error for name in ("Missing", "American Female", "British Male"))
    assert not requests


async def test_connection_refused():
    """Report connection errors while keeping the error nonfatal."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        _, port = sock.getsockname()
        _, upstream = await run_test(
            Zonos3TTSService(base_url=f"http://127.0.0.1:{port}"),
            frames_to_send=[TTSSpeakFrame("Hello.")],
        )
    [error] = [frame for frame in upstream if isinstance(frame, ErrorFrame) and frame.exception]
    assert isinstance(error.exception, aiohttp.ClientConnectorError)
    assert not error.fatal


async def test_interruption_closes_http_response(backend):
    """Interrupt after the first sample and observe a disconnect while the session is open."""
    url, requests, _, disconnected, _, _ = backend

    class InterruptOnAudio(Zonos3TTSService):
        async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
            await super().push_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame):
                await self.pipeline_worker.queue_frame(InterruptionFrame())
            if isinstance(frame, InterruptionFrame):
                await self.pipeline_worker.queue_frame(EndFrame())

    async with aiohttp.ClientSession() as session:
        tts = InterruptOnAudio(base_url=url, aiohttp_session=session)
        downstream, upstream = await asyncio.wait_for(
            run_test(
                tts,
                frames_to_send=[TTSSpeakFrame("Interrupt me.")],
                pipeline_params=PipelineParams(audio_out_sample_rate=44100),
                send_end_frame=False,
            ),
            timeout=5,
        )
        await asyncio.wait_for(disconnected.wait(), timeout=2)
        assert not session.closed

    assert len(requests) == 1
    assert not [frame for frame in upstream if isinstance(frame, ErrorFrame)]
    assert sum(isinstance(frame, TTSAudioRawFrame) for frame in downstream) == 1
    assert sum(isinstance(frame, InterruptionFrame) for frame in downstream) == 1


async def test_clone_settings_and_token(backend, tmp_path):
    """Cache clips across utterances and apply runtime settings as whole values."""
    url, requests, speaker_requests, _, uploads, headers = backend
    clip = tmp_path / "voice.wav"
    clip.write_bytes(b"clip")
    settings = Zonos3TTSService.Settings
    async with aiohttp.ClientSession(headers={"Authorization": "Bearer caller"}) as session:
        tts = Zonos3TTSService(
            base_url=url,
            aiohttp_session=session,
            access_token="service-secret",
            settings=settings(voice="v2"),
        )
        downstream, upstream = await run_test(
            tts,
            frames_to_send=[
                TTSSpeakFrame("Named."),
                TTSUpdateSettingsFrame(
                    delta=settings(
                        voice_audio=clip,
                        controls={"mood.valence": 3.2},
                        steer_hold=0.5,
                        speaker_mode="reference",
                        speaking_rate=12,
                        laci=False,
                        min_p=0.05,
                        repetition_window=16,
                        repetition_codebooks=2,
                        max_tokens=120,
                    )
                ),
                TTSSpeakFrame("Clone."),
                TTSUpdateSettingsFrame(
                    delta=settings(
                        voice_audio=str(clip),
                        controls={"mood.arousal": 2},
                    )
                ),
                TTSSpeakFrame("Still cloned."),
                TTSUpdateSettingsFrame(delta=settings(voice_audio=None, controls=None)),
                TTSSpeakFrame("Named again."),
                TTSSpeakFrame("Echo token."),
            ],
            pipeline_params=PipelineParams(audio_out_sample_rate=44100),
        )
        assert session.headers["Authorization"] == "Bearer caller"
    [error] = [
        frame
        for frame in upstream
        if isinstance(frame, ErrorFrame) and frame.error.startswith("ZONOS3 synthesis failed:")
    ]
    assert "400" in error.error
    assert "service-secret" not in repr(error)
    assert "service-secret" not in repr(tts)
    assert b"".join(f.audio for f in downstream if isinstance(f, TTSAudioRawFrame)) == _PCM * 4
    assert speaker_requests == ["/v2/speakers"]
    assert uploads == [{"speaker_audio_base64": "Y2xpcA==", "speaker_audio_name": "voice.wav"}]
    assert all(header["Authorization"] == "Bearer service-secret" for header in headers)
    clone_headers = [
        header["X-TTS-Session-ID"] for header in headers if "X-TTS-Session-ID" in header
    ]
    assert len(clone_headers) == 3 and len(set(clone_headers)) == 1
    options = {
        "stream": True,
        "speaker_embedding_id": "clip-1",
        "steer_hold": 0.5,
        "speaker_mode": "reference",
        "condition_values": {"speaking_rate": 12},
        "laci": False,
        "min_p": 0.05,
        "repetition_window": 16,
        "repetition_codebooks": 2,
        "max_tokens": 120,
    }
    assert requests == [
        {"text": "Named.", "stream": True, "speaker_embedding_id": "v2"},
        {**options, "text": "Clone.", "controls": {"mood.valence": 3.2}},
        {**options, "text": "Still cloned.", "controls": {"mood.arousal": 2}},
        {**options, "text": "Named again.", "speaker_embedding_id": "v2"},
        {**options, "text": "Echo token.", "speaker_embedding_id": "v2"},
    ]


@pytest.mark.parametrize("missing_twice", [False, True])
async def test_missing_clone_reuploads_once(backend, tmp_path, missing_twice):
    """Retry a stale clip ID once before audio has been received."""
    url, requests, _, _, uploads, headers = backend
    clip = tmp_path / "voice.wav"
    clip.write_bytes(b"clip")
    downstream, upstream = await run_test(
        Zonos3TTSService(base_url=url, settings=Zonos3TTSService.Settings(voice_audio=clip)),
        frames_to_send=[
            TTSSpeakFrame("Initial clip."),
            TTSSpeakFrame("Restart." if missing_twice else "Expired."),
        ],
        pipeline_params=PipelineParams(audio_out_sample_rate=44100),
    )
    errors = [frame for frame in upstream if isinstance(frame, ErrorFrame) and frame.exception]
    assert len(errors) == int(missing_twice)
    if errors:
        assert "Unknown cached speaker id 'clip-2'" in errors[0].error
    assert len(uploads) == 2
    assert [body["speaker_embedding_id"] for body in requests] == ["clip-1", "clip-1", "clip-2"]
    assert len({header["X-TTS-Session-ID"] for header in headers}) == 1
    audio = b"".join(f.audio for f in downstream if isinstance(f, TTSAudioRawFrame))
    assert audio == _PCM * (1 if missing_twice else 2)


@pytest.mark.parametrize("exists", [False, True])
async def test_bad_clip(backend, tmp_path, exists):
    """Surface unreadable files and backend decoding errors without generating."""
    url, requests, speaker_requests, _, uploads, _ = backend
    clip = tmp_path / "bad.wav"
    if exists:
        clip.write_bytes(b"not audio")
    _, upstream = await run_test(
        Zonos3TTSService(base_url=url, settings=Zonos3TTSService.Settings(voice_audio=clip)),
        frames_to_send=[TTSSpeakFrame("Hello.")],
    )
    [error] = [
        frame
        for frame in upstream
        if isinstance(frame, ErrorFrame) and frame.error.startswith("ZONOS3 synthesis failed:")
    ]
    assert ("Invalid reference audio" if exists else "bad.wav") in error.error
    assert not requests and not speaker_requests
    assert len(uploads) == int(exists)
