# Changelog

## 0.3.0

- Add bearer authentication and session-cached voice cloning to the HTTP service.
- Expose speaker mode, steering, speaking rate, LACI, and additional sampling settings.
- Support reference clips in the local runtime and report unavailable steering and LACI assets.
- Add a live feature check that writes WAVs and JSON results, and a workflow that runs it
  against the mlx server on Apple Silicon.
- Document sgl settings for 24 GB GPUs and the mlx setup.
- Test with Pipecat 1.19.0 and with Zyphra's ggml, sgl and mlx servers.

## 0.2.0

- Add `Zonos3LocalTTSService`, which runs Zyphra's reference synthesizer in the bot process.
  It loads the release text rows and the codec decoder up front, when the model loads, and
  stops synthesis at its next audio callback on interruption.
- Add `Zonos3LocalTTSService.preload()` so the model can load before the pipeline starts.
- Support preset voices through reference codes (`<name>.codes.npy`) or speaker embeddings
  (`<name>.embedding.npy`).
- Add the `local` extra and `examples/voice-zonos3-local.py`.
- Package metadata: Python 3.11+ classifiers.

## 0.1.0

- Add streaming HTTP synthesis for Zyphra's ggml, sgl, and mlx ZONOS3 servers.
- Resolve voices by speaker ID or label.
- Support runtime settings updates through `TTSUpdateSettingsFrame`.
- Handle interruptions by dropping the streaming response.
- Include a voice bot example and a live-server smoke script.
