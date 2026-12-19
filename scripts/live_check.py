"""Check ZONOS3 features through Pipecat and save audio for separate transcription."""

import argparse
import asyncio
import json
import wave
from pathlib import Path
from time import perf_counter

import aiohttp
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    InterruptionFrame,
    MetricsFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.frame_processor import FrameDirection
from pipecat.tests.utils import run_test

from pipecat_zonos3 import Zonos3TTSService
from pipecat_zonos3._audio import SAMPLE_RATE

_TEXT = "The morning train crossed the river just as the sun rose above the hills."
_INTERRUPTED = (
    "We packed our bags before dawn and walked down to the station. "
    "It was still quiet when we reached the platform, so we waited under the clock."
)
_RECOVERY = "This is the next utterance after the interruption."
_CASES = (
    "default",
    "named",
    "clone",
    "hidden",
    "raw",
    "slow",
    "fast",
    "laci",
    "min_p",
    "repetition",
    "interruption",
)


class _InterruptOnAudio(Zonos3TTSService):
    interrupted_context: str | None = None

    async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
        await super().push_frame(frame, direction)
        if isinstance(frame, TTSAudioRawFrame) and self.interrupted_context is None:
            self.interrupted_context = frame.context_id
            await self.pipeline_worker.queue_frame(InterruptionFrame())
        elif isinstance(frame, InterruptionFrame):
            await self.pipeline_worker.queue_frame(TTSSpeakFrame(_RECOVERY))
            await self.pipeline_worker.queue_frame(EndFrame())
        elif isinstance(frame, ErrorFrame):
            await self.pipeline_worker.queue_frame(EndFrame())


async def _check_case(name, settings, args, session):
    interrupt = name == "interruption"
    service_type = _InterruptOnAudio if interrupt else Zonos3TTSService
    service = service_type(
        base_url=args.url,
        aiohttp_session=session,
        access_token=args.token,
        settings=settings,
    )
    first_text = _INTERRUPTED if interrupt else _TEXT
    text = first_text + " " + _RECOVERY if interrupt else first_text
    audio = b""
    ttfb = None
    error = None
    started = perf_counter()
    try:
        if name == "clone" and args.clip is None:
            raise ValueError("The clone case requires --clip")
        async with asyncio.timeout(250 if interrupt else 125):
            downstream, upstream = await run_test(
                service,
                frames_to_send=[TTSSpeakFrame(first_text)],
                pipeline_params=PipelineParams(
                    audio_out_sample_rate=SAMPLE_RATE,
                    enable_metrics=True,
                    send_initial_empty_metrics=False,
                ),
                send_end_frame=not interrupt,
                start_timeout=10,
            )
        chunks = [frame for frame in downstream if isinstance(frame, TTSAudioRawFrame)]
        audio = b"".join(frame.audio for frame in chunks)
        ttfb = next(
            (
                metric.value
                for frame in downstream
                if isinstance(frame, MetricsFrame)
                for metric in frame.data
                if isinstance(metric, TTFBMetricsData)
            ),
            None,
        )
        errors = [frame.error for frame in upstream if isinstance(frame, ErrorFrame)]
        if errors:
            raise ValueError("\n".join(errors))
        if not audio:
            raise ValueError("No audio received")
        if interrupt and (
            not any(isinstance(frame, InterruptionFrame) for frame in downstream)
            or {frame.context_id for frame in chunks} == {service.interrupted_context}
        ):
            raise ValueError("Expected an interruption followed by audio from a new context")
    except TimeoutError:
        error = "Timed out waiting for the Pipecat pipeline"
    except Exception as exc:
        error = str(exc) or type(exc).__name__
    wall = perf_counter() - started
    if error and args.token:
        error = error.replace(args.token, "[redacted]")
    # Preserve partial or empty output for failed cases as well.
    with wave.open(str(args.output_dir / f"{name}.wav"), "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(audio)
    result = {
        "ok": error is None,
        "error": error,
        "ttfb_seconds": ttfb,
        "audio_seconds": len(audio) / (2 * SAMPLE_RATE),
        "wall_seconds": wall,
        "text": text,
    }
    print(f"{name}: {error or 'ok'}")
    return result


async def _run(args):
    settings = Zonos3TTSService.Settings
    cases = (
        settings(),
        settings(voice=args.voice),
        settings(voice_audio=args.clip, speaker_mode=args.clone_mode),
        settings(controls={"mood.valence": 3.2}, steer_hold=1),
        settings(voice=args.voice, speaker_mode="embedding", controls={"identity.gender": 1.5}),
        settings(seed=42, speaking_rate=10),
        settings(seed=42, speaking_rate=22),
        settings(laci=True),
        settings(min_p=0.05),
        settings(repetition_penalty=1.5, repetition_window=32, repetition_codebooks=2),
        settings(),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    timeout = aiohttp.ClientTimeout(total=120, sock_connect=5)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for name, options in zip(_CASES, cases):
            if name not in args.skip:
                results[name] = await _check_case(name, options, args, session)
    (args.output_dir / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    return 0 if all(result["ok"] for result in results.values()) else 1


def main():
    """Run the selected live cases and return a failing exit status on error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Root URL of the ZONOS3 server")
    parser.add_argument("--clip", type=Path, help="Reference audio file for the clone case")
    parser.add_argument(
        "--clone-mode",
        choices=("embedding", "reference"),
        help="Speaker mode of the clone case (default: the server's)",
    )
    parser.add_argument("--token", help="Server bearer token")
    parser.add_argument(
        "--voice", default="AmericanFemale", help="Speaker ID or label for named and raw cases"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("live-check"))
    parser.add_argument(
        "--skip",
        action="append",
        choices=_CASES,
        default=[],
        metavar="NAME",
        help="Skip a case (repeatable). Cases: " + ", ".join(_CASES),
    )
    raise SystemExit(asyncio.run(_run(parser.parse_args())))


if __name__ == "__main__":
    main()
