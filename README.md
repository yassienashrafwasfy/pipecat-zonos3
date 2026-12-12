# pipecat-zonos3

[![PyPI version](https://img.shields.io/pypi/v/pipecat-zonos3)](https://pypi.org/project/pipecat-zonos3/) [![Python versions](https://img.shields.io/pypi/pyversions/pipecat-zonos3)](https://pypi.org/project/pipecat-zonos3/) [![License: BSD-2-Clause](https://img.shields.io/github/license/yassienashrafwasfy/pipecat-zonos3)](https://github.com/yassienashrafwasfy/pipecat-zonos3/blob/main/LICENSE) [![PyPI downloads](https://img.shields.io/pypi/dm/pipecat-zonos3)](https://pypistats.org/packages/pipecat-zonos3) [![Pipecat](https://img.shields.io/badge/Pipecat-1.18-blue)](https://github.com/pipecat-ai/pipecat) [![ZONOS3-Mini](https://img.shields.io/badge/model-ZONOS3--Mini-purple)](https://github.com/Zyphra/ZONOS3-Mini) [![GitHub release](https://img.shields.io/github/v/release/yassienashrafwasfy/pipecat-zonos3)](https://github.com/yassienashrafwasfy/pipecat-zonos3/releases) [![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000)](https://github.com/astral-sh/ruff)

Stream speech from Zyphra's multilingual ZONOS3-Mini model in a Pipecat pipeline. The HTTP
service works with Zyphra's ggml, CUDA sgl, and Apple Silicon mlx servers.

- Streams mono PCM16 frames at 44.1 kHz. Pipecat resamples them for the pipeline output.
- Resolves voices by speaker ID or label and supports runtime settings updates.
- Reports Pipecat time-to-first-byte and text usage metrics.

## Install

```sh
pip install pipecat-zonos3
```

Use Python 3.11 or newer because Pipecat 1.18.0 requires it. To install this checkout
before release, run `pip install .` from the package directory.

## Run a ZONOS3 server

### ggml on CPU

Install a C++ toolchain, CMake, stable Rust with Cargo, and the Hugging Face CLI.
Then build the server and download the GGUF files from the
[ZONOS3-Mini weights repository](https://huggingface.co/Zyphra/ZONOS3-Mini/tree/main/gguf).

```sh
git clone --recurse-submodules https://github.com/Zyphra/ZONOS3-Mini.git
cd ZONOS3-Mini/servers/ggml
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
hf download Zyphra/ZONOS3-Mini gguf/backbone-ptq.gguf gguf/zac-keep2.gguf gguf/spk-encoder.gguf --local-dir .
./build/zonos3-server gguf/backbone-ptq.gguf --cpu \
  --tts-default-voices-dir ../../assets/default_voices --port 1919
```

See the [ggml server guide](https://github.com/Zyphra/ZONOS3-Mini/tree/main/servers/ggml)
for build prerequisites, optional assets, and accelerator backends.

### sgl on NVIDIA CUDA

Use a recursive checkout of Zyphra's repository and follow Zyphra's Linux and CUDA
toolkit prerequisites. Run the commands below from the checkout root.

```sh
uv sync --locked --all-packages
servers/sgl/scripts/serve.sh
```

Both examples use port 1919. See the
[Zyphra quick start](https://github.com/Zyphra/ZONOS3-Mini#quick-start) for sgl and mlx
setup and the [HTTP API guide](https://github.com/Zyphra/ZONOS3-Mini/blob/main/docs/api.md)
for the endpoint contract.

## Use in a Pipecat pipeline

```python
from pipecat.frames.frames import TTSUpdateSettingsFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.transcriptions.language import Language

from pipecat_zonos3 import Zonos3TTSService

tts = Zonos3TTSService(
    base_url="http://127.0.0.1:1919",
    settings=Zonos3TTSService.Settings(voice="AmericanFemale", language=Language.EN_US),
)

pipeline = Pipeline(
    [transport.input(), stt, user_aggregator, llm, tts, transport.output(), assistant_aggregator]
)

# Send the settings update after your PipelineWorker starts.
await worker.queue_frame(TTSUpdateSettingsFrame(delta=Zonos3TTSService.Settings(temperature=0.7)))
```

Set `aiohttp_session` to reuse a caller-managed HTTP session. If the service creates
its own session, Pipecat closes it during pipeline cleanup.

### Settings

Omitted fields in a settings update retain their values. Set a field to `None` to
restore its default behavior.

| Setting | Type | Behavior when set |
| --- | --- | --- |
| `voice` | `str` | Selects the speaker by ID or label. |
| `language` | `Language` or `str` | Accepts a Pipecat language or ZONOS3 code such as `en_gb`, `ar`, or `cmn`. |
| `seed` | `int` | Sets the sampling seed. |
| `temperature` | `float` | Sets the sampling temperature. |
| `top_k` | `int` | Caps sampling candidates. The API field is named `topk`. |
| `top_p` | `float` | Sets the nucleus sampling threshold. |
| `repetition_penalty` | `float` | Penalizes repeated tokens. |
| `silence_prefill_frames` | `int` | Sets the silence prefill length. Use `0` to disable it. |
| `start_immediately` | `bool` | Requests early speech on checkpoints with a start marker. |

With `None`, each synthesis option uses the backend default. Language defaults to
`en_us`.

### Voices

The service caches `GET /v2/speakers` for its lifetime. It matches an exact speaker
ID first, then the first case-insensitive label substring. If `voice` is unset, the
service chooses the first listed speaker. An unknown voice produces a Pipecat error
with the labels available on that server.

### Interruptions

Pipecat stops client-side playback immediately on interruption and drops the HTTP
response. The sgl server has no generation abort, so it finishes the interrupted
request server-side.

## Run the examples

Install the Pipecat runner, WebRTC transport, and STT/LLM extras into the environment
used for the examples. Set `DEEPGRAM_API_KEY` and `OPENAI_API_KEY` in the shell or `.env`.

```sh
pip install 'pipecat-ai[runner,webrtc,deepgram,openai]>=1.18.0,<2'
ZONOS3_URL=http://127.0.0.1:1919 python examples/voice-zonos3.py -t webrtc
```

To verify a server without STT, an LLM, or a transport, run
`python scripts/smoke.py http://127.0.0.1:1919`. It prints TTFB and audio duration and
writes `out.wav`.

## Roadmap

An in-process service that runs Zyphra's reference synthesizer is in progress on the
`local-service-wip` branch.

## Compatibility and license

Tested with Pipecat 1.18.0 against Zyphra's ggml CPU server on Python 3.12. Licensed under the BSD 2-Clause License.
This community integration is unaffiliated with Zyphra or Daily.
