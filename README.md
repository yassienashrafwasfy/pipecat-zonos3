# pipecat-zonos3

Stream speech from Zyphra's multilingual ZONOS3-Mini model in a Pipecat pipeline. The HTTP
service works with Zyphra's ggml, CUDA sgl, and Apple Silicon mlx servers. The optional
local service runs Zyphra's Python reference synthesizer in the bot process.

- Streams mono PCM16 frames at 44.1 kHz. Pipecat resamples them for the pipeline output.
- Resolves HTTP voices by speaker ID or label and supports runtime settings updates.
- Reports Pipecat time-to-first-byte and text usage metrics.

## Install

```sh
pip install pipecat-zonos3
```

Use Python 3.11 or newer for the HTTP service because Pipecat 1.18.0 requires it.
The HTTP service has no PyTorch dependency. To install this checkout before release,
run `pip install .` from the package directory.

### In-process synthesis

Use Python 3.12 or newer for Zyphra's runtime. The `local` extra marks this optional
integration. Install the runtime from the repository's `model` subdirectory separately.
Include Zyphra's `fusealign-hub` Git package so pip can resolve the runtime's aligner dependency.

```sh
pip install 'pipecat-zonos3[local]'
pip install 'git+https://github.com/Zyphra/ZONOS3-Mini.git#subdirectory=model' \
  'fusealign-hub @ git+https://github.com/Zyphra/fusealign-multilingual.git'
```

Zyphra's runtime requires `descript-audio-codec`, whose `descript-audiotools` dependency pins
`protobuf<3.20`. That conflicts with `pipecat-ai` (`protobuf>=5.29.6`), and no wheel of the old
protobuf exists for Python 3.13, so pip reports `ResolutionImpossible`. The service runs with a
current protobuf, so install a copy of the `descript-audiotools==0.7.2` wheel whose `METADATA`
has the `Requires-Dist: protobuf...` line removed before installing the packages above. Zyphra's
runtime also pins `torch` and `torchaudio` to 2.9.1, so pip replaces a newer preinstalled PyTorch.

Use `pip install '.[local]'` for a source checkout. The runtime installs PyTorch and
downloads the release checkpoint and codec weights as needed. See
[Zyphra's setup instructions](https://github.com/Zyphra/ZONOS3-Mini#quick-start)
for platform-specific dependencies and the upstream uv workspace setup.

Loading the model happens when the pipeline starts, and the first run also downloads about
2 GB. Await `service.preload()` before running the pipeline, or raise the worker's
`start_timeout_secs`, because Pipecat stops a pipeline that takes longer than 20 seconds to start.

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

## Compatibility and license

Tested with Pipecat v1.18.0 on Python 3.12. Licensed under the BSD 2-Clause License.
This community integration is unaffiliated with Zyphra or Daily.
