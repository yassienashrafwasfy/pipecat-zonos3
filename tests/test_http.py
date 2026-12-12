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

    async def speakers(request):
        speaker_requests.append(request.path)
        return web.json_response(
            {"speakers": [_speaker("v1", "American Female"), _speaker("v2", "British Male")]}
        )

    async def generate(request):
        body = await request.json()
        requests.append(body)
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
    async with TestServer(app) as server:
        yield str(server.make_url("/")), requests, speaker_requests, disconnected


async def test_stream_and_update_settings(backend):
    """Send settings deltas through Pipecat and keep speaker discovery cached."""
    url, requests, speaker_requests, _ = backend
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
    url, requests, _, _ = backend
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
    url, requests, _, _ = backend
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
    url, requests, _, disconnected = backend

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
