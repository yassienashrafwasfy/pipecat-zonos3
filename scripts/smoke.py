"""Synthesize a few sentences with a live ZONOS3 server and write a WAV file."""

import argparse
import asyncio
import wave
from pathlib import Path

import aiohttp
from pipecat.frames.frames import ErrorFrame, MetricsFrame, TTSAudioRawFrame, TTSSpeakFrame
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.tests.utils import run_test

from pipecat_zonos3 import Zonos3TTSService

_SAMPLE_RATE = 44100
_SENTENCES = (
    "Hello from Pipecat and Zonos.",
    "This audio is streamed from the Zonos speech server.",
    "The quick brown fox jumps over the lazy dog.",
)


async def synthesize(url: str, output: Path):
    """Write speech at its source sample rate and print Pipecat's TTFB metrics."""
    timeout = aiohttp.ClientTimeout(total=120, sock_connect=5)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        downstream, upstream = await run_test(
            Zonos3TTSService(base_url=url, aiohttp_session=session),
            frames_to_send=[TTSSpeakFrame(sentence) for sentence in _SENTENCES],
            pipeline_params=PipelineParams(
                audio_out_sample_rate=_SAMPLE_RATE,
                enable_metrics=True,
                send_initial_empty_metrics=False,
            ),
        )

    errors = [frame.error for frame in upstream if isinstance(frame, ErrorFrame)]
    if errors:
        raise SystemExit("\n".join(errors))
    audio = b"".join(frame.audio for frame in downstream if isinstance(frame, TTSAudioRawFrame))
    if not audio:
        raise SystemExit("The ZONOS3 server returned no audio.")

    for frame in downstream:
        if isinstance(frame, MetricsFrame):
            for metric in frame.data:
                if isinstance(metric, TTFBMetricsData):
                    print(f"TTFB {metric.value * 1000:.1f} ms")

    with wave.open(str(output), "wb") as wav:
        wav.setparams((1, 2, _SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(audio)
    print(f"Wrote {len(audio) / (2 * _SAMPLE_RATE):.3f} seconds of audio to {output}")


def main():
    """Parse a server URL and optional output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Root URL of the ZONOS3 server")
    parser.add_argument("--output", type=Path, default=Path("out.wav"))
    args = parser.parse_args()
    asyncio.run(synthesize(args.url, args.output))


if __name__ == "__main__":
    main()
