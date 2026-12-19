# pipecat-zonos3

[![PyPI version](https://img.shields.io/pypi/v/pipecat-zonos3)](https://pypi.org/project/pipecat-zonos3/) [![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://pypi.org/project/pipecat-zonos3/) [![License: BSD-2-Clause](https://img.shields.io/github/license/yassienashrafwasfy/pipecat-zonos3)](https://github.com/yassienashrafwasfy/pipecat-zonos3/blob/main/LICENSE) [![PyPI downloads](https://img.shields.io/pypi/dm/pipecat-zonos3)](https://pypistats.org/packages/pipecat-zonos3) [![Pipecat](https://img.shields.io/badge/Pipecat-1.19-blue)](https://github.com/pipecat-ai/pipecat) [![ZONOS3-Mini](https://img.shields.io/badge/model-ZONOS3--Mini-purple)](https://github.com/Zyphra/ZONOS3-Mini) [![GitHub release](https://img.shields.io/github/v/release/yassienashrafwasfy/pipecat-zonos3)](https://github.com/yassienashrafwasfy/pipecat-zonos3/releases) [![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000)](https://github.com/astral-sh/ruff)

Stream speech from Zyphra's multilingual ZONOS3-Mini model in a Pipecat pipeline. The HTTP
service works with Zyphra's ggml, CUDA sgl, and Apple Silicon mlx servers. The optional
local service runs Zyphra's Python reference synthesizer in the bot process.

- Streams mono PCM16 frames at 44.1 kHz. Pipecat resamples them for the pipeline output.
- Clones a voice from an audio clip, or picks a server voice by speaker ID or label.
- Controls emotion, style and speaking rate. Settings can change during a conversation.
- Connects to token-protected servers.
- Reports Pipecat time-to-first-byte and text usage metrics.

## Install

```sh
pip install pipecat-zonos3
```

Use Python 3.11 or newer for the HTTP service because Pipecat requires it.
The HTTP service has no PyTorch dependency. To install from a source
checkout, run `pip install .` from the package directory.

### In-process synthesis

Use Python 3.12 or newer for Zyphra's runtime. The `local` extra marks this optional
integration; it adds no packages, so install the runtime from the repository's `model`
subdirectory separately, with Zyphra's `fusealign-hub` Git package so pip can resolve the
runtime's aligner dependency.

Zyphra's runtime requires `descript-audio-codec`, whose `descript-audiotools` dependency pins
`protobuf<3.20`. That conflicts with `pipecat-ai` (`protobuf>=5.29.6`), and no wheel of the old
protobuf exists for Python 3.13, so pip reports `ResolutionImpossible`. The service runs with a
current protobuf, so first install a copy of the `descript-audiotools==0.7.2` wheel without that
one requirement:

```sh
pip download --no-deps --dest wheels descript-audiotools==0.7.2
python - <<'EOF'
import zipfile
from pathlib import Path

source = next(Path("wheels").glob("descript_audiotools-*.whl"))
patched = source.parent / "patched" / source.name
patched.parent.mkdir()
with zipfile.ZipFile(source) as src, zipfile.ZipFile(patched, "w", zipfile.ZIP_DEFLATED) as dst:
    for item in src.infolist():
        data = src.read(item)
        if item.filename.endswith(".dist-info/METADATA"):
            lines = data.decode().splitlines(keepends=True)
            data = "".join(
                line for line in lines if not line.lower().startswith("requires-dist: protobuf")
            ).encode()
        dst.writestr(item, data)
EOF
pip install wheels/patched/descript_audiotools-*.whl
```

Then install the runtime and the service:

```sh
pip install 'pipecat-zonos3[local]' \
  'git+https://github.com/Zyphra/ZONOS3-Mini.git#subdirectory=model' \
  'fusealign-hub @ git+https://github.com/Zyphra/fusealign-multilingual.git'
```

The runtime pins `torch` and `torchaudio` to 2.9.1, so pip replaces a newer preinstalled
PyTorch. On Colab, run `pip uninstall -y torchvision torchcodec` before that command: the
preinstalled copies do not match the pinned PyTorch and break `transformers` pipelines.
See [Zyphra's setup instructions](https://github.com/Zyphra/ZONOS3-Mini#quick-start) for
platform-specific dependencies and the upstream uv workspace setup. Use `pip install '.[local]'`
for a source checkout.

The first load downloads about 10.5 GB from Hugging Face: the language model (about 2 GB, the
whole `lm/zonos3_mini` folder) and the codec decoder files (about 8.5 GB). Loading happens when the
pipeline starts, and the service also loads the codec decoder then, so the first request does not
wait for it (on a Colab T4 that load alone took 74 seconds with the files cached). Await
`service.preload()` before running the pipeline, or raise the worker's `start_timeout_secs`,
because Pipecat stops a pipeline that takes longer than 20 seconds to start.

With the default release checkpoint, the service adds Zyphra's release phoneme, start and pause
text rows, as `python -m zonos3.reference` does. A checkpoint you pass as `model` loads without
extra rows.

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
servers/sgl/scripts/serve.sh --memory-ratio 0.15
```

The script's default `--memory-ratio 0.5` runs out of memory on a 24 GB L4, and 0.25 returned
HTTP 500 for the first four requests after each start. With 0.15 the first request succeeded.
It took about 24 seconds, because the server loads its reference encoder then, so send one
request before a user connects. Larger GPUs can keep the default.

### mlx on Apple Silicon

Install ffmpeg (`brew install ffmpeg`) so the server can decode compressed reference clips.
From the root of a checkout with the `third_party/fusealign-multilingual` submodule:

```sh
uv sync --locked --package zonos3-mlx
hf download Zyphra/ZONOS3-Mini gguf/backbone-ptq.gguf gguf/zac-keep2.gguf gguf/spk-encoder.gguf \
  gguf/steer.gguf --local-dir servers/ggml
servers/mlx/scripts/serve.sh
```

These files clone voices with `speaker_mode="embedding"`. Reference mode also needs
`gguf/zac-encoder.gguf` and `gguf/ssl-teacher.gguf` (5.6 GB together).

All three examples use port 1919. See the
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
    settings=Zonos3TTSService.Settings(voice="Savannah", language=Language.EN_US),
)

pipeline = Pipeline(
    [transport.input(), stt, user_aggregator, llm, tts, transport.output(), assistant_aggregator]
)

# Send the settings update after your PipelineWorker starts.
await worker.queue_frame(TTSUpdateSettingsFrame(delta=Zonos3TTSService.Settings(temperature=0.7)))
```

Set `aiohttp_session` to reuse a caller-managed HTTP session. If the service creates
its own session, Pipecat closes it during pipeline cleanup. Set `access_token` on
`Zonos3TTSService` to send an `Authorization: Bearer` header on speaker discovery,
uploads, and generation. The service leaves caller-managed session headers intact.

Use the local service in the same pipeline to run the reference runtime in process.

```python
from pipecat_zonos3 import Zonos3LocalTTSService

tts = Zonos3LocalTTSService(
    device="cpu",
    dtype="float32",
    voices_dir="/path/to/ZONOS3-Mini/assets/default_voices",
    settings=Zonos3LocalTTSService.Settings(voice="AmericanFemale"),
)
```

The local service defaults to the release checkpoint. Pass `model` at construction
to use a local checkpoint directory or a different `hf://` checkpoint.

### Settings

Omitted fields in a settings update retain their values. Set a field to `None` to
restore its default behavior.

| Setting | Type | Behavior when set |
| --- | --- | --- |
| `voice` | `str` | Selects the HTTP speaker or a local voice preset. |
| `voice_audio` | `str` or `Path` | Clones a reference clip and takes precedence over `voice`. |
| `speaker_mode` | `"embedding"` or `"reference"` | Selects the speaker embedding or reference prefix when supported by the checkpoint. |
| `controls` | `dict[str, float]` | Sets steering doses by name, for example `{"mood.valence": 3.2}`. Updates replace the entire mapping. |
| `steer_hold` | `float` | Keeps a fraction of the hidden steering dose after the ramp. Values run from 0 to 1. |
| `speaking_rate` | `float` | Conditions rate in UTF-8 bytes per second. |
| `laci` | `bool` | Enables alignment-based regeneration with LACI heads for the requested language. |
| `min_p` | `float` | Filters tokens below this fraction of the most likely token's probability. |
| `repetition_window` | `int` | Sets the number of recent codec frames used for the repetition penalty. |
| `repetition_codebooks` | `int` | Sets how many codebooks the repetition penalty covers. Use a negative value for all codebooks. |
| `max_tokens` | `int` | Limits generation to a positive number of codec frames, subject to the backend's context budget. |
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

The HTTP service caches `GET /v2/speakers` for its lifetime. It matches an exact speaker
ID first, then the first case-insensitive label substring. If `voice` is unset, the
service chooses the first listed speaker. An unknown voice produces a Pipecat error
with the labels available on that server.

The local service accepts a preset name or a path to a `.npy` file. ZONOS3-Mini conditions on
codec codes, so a preset name selects `<name>.codes.npy` in `voices_dir` (the clips in the
ZONOS3-Mini repository's `assets/default_voices` ship with one). Checkpoints that take a
speaker embedding select `<name>.embedding.npy` instead. Without a voice, it uses the
reference runtime's default conditioning.

### Voice cloning

Set `voice_audio` in `Settings` or send it in a `TTSUpdateSettingsFrame` delta. Set
it to `None` to switch back to `voice`. The HTTP service uploads each clip path once
per service instance and reuses the returned session voice ID. If the server loses
that ID, the service uploads the clip again and retries once before any audio is emitted.
The server needs the encoder assets for the selected speaker mode.

The local service passes the clip directly to the reference runtime. Reference-mode
clip encoding requires CUDA with the dual codec. Embedding mode requires the speaker
encoder. Local preset files can be used with the corresponding speaker mode.

### Steering and reliability

Steering requires a server with a steering bundle. Raw control sets such as `identity.gender`
require `speaker_mode="embedding"` and a voice with an embedding, otherwise the server
returns HTTP 400. Set `controls=None` to clear the mapping. A `steer_hold` below 1
requires a bundle with `steer_release`. A value of 1 keeps the dose constant.

`speaking_rate` maps to `condition_values.speaking_rate`. The server accepts finite
values in UTF-8 bytes per second and selects a checkpoint-specific bucket. The release
checkpoint has edges from 6.546 to 29.25 bytes per second. Values below the first edge
or at or above the last edge use the outer buckets. Try 10 for slower and 22 for faster
speech. Inspect `/v2/capabilities` for the server's condition edges.

For `laci=True`, start the server with LACI heads for the synthesis language
(`LACI_ALL=1` with the upstream serve scripts). The local service loads neither a
steering bundle nor LACI heads, so nonempty `controls`, `steer_hold` below 1, and
`laci=True` produce errors. The local runtime supports speaker mode, rate conditioning,
and the sampling settings when the checkpoint supports them.

### Interruptions

Pipecat stops client-side playback immediately on interruption and drops the HTTP
response. The sgl server has no generation abort, so it finishes the interrupted
request server-side. The local worker stops synthesis at its next audio callback.

## Run the examples

Install the Pipecat runner, WebRTC transport, and STT/LLM extras into the environment
used for the examples. Set `DEEPGRAM_API_KEY` and `OPENAI_API_KEY` in the shell or `.env`.

```sh
pip install 'pipecat-ai[runner,webrtc,deepgram,openai]>=1.18.0,<2'
ZONOS3_URL=http://127.0.0.1:1919 python examples/voice-zonos3.py -t webrtc
```

Install the runtime before running the local example.

```sh
ZONOS3_VOICES_DIR=/path/to/ZONOS3-Mini/assets/default_voices \
ZONOS3_VOICE=AmericanFemale python examples/voice-zonos3-local.py -t webrtc
```

To verify a server without STT, an LLM, or a transport, run
`python scripts/smoke.py http://127.0.0.1:1919`. It prints TTFB and audio duration and
writes `out.wav`.

For the API feature checks, run:

```sh
python scripts/live_check.py http://127.0.0.1:1919 --clip reference.wav --output-dir live-check
```

Use `--token` for an authenticated server, `--voice` to pick a named speaker, or
repeat `--skip NAME` for capabilities the server lacks. The script saves one WAV
per case and reports errors, TTFB, and durations in `results.json`. It exits nonzero
on failure. Transcribe the WAVs separately to check intelligibility.

## Compatibility and license

Tested with Pipecat v1.18.0 and v1.19.0. Zyphra's servers were tested at commit 77a3baf:

| Server | Hardware | Tested |
| --- | --- | --- |
| sgl | NVIDIA L4 (24 GB) | Every case of `scripts/live_check.py` on both Pipecat versions, and access tokens |
| mlx | GitHub's macOS 15 runner (virtual M1, 7 GB) | The same cases on v1.19.0 with embedding-mode cloning, and access tokens |
| ggml | x86-64 CPU | The same cases on v1.19.0 with embedding-mode cloning, and access tokens |

Whisper large-v3-turbo transcribed the sgl and mlx test sentences correctly, apart from "hill" for
"hills" at the fast speaking rate. `laci=True` ran on all three servers but did not change the
output of these short sentences in a same-seed comparison on sgl.

The settings added to the local service in 0.3.0 have unit tests only. Version 0.2.0 of the
local service was tested on a Colab T4 (Python 3.13, PyTorch 2.9.1, Zyphra
runtime commit 77a3baf), where Whisper base.en transcribed its speech as the input text, apart from how it spelled
"Pipecat" and "Zonos".
Licensed under the BSD 2-Clause License.
This community integration is unaffiliated with Zyphra or Daily.
