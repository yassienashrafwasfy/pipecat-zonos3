# Changelog

## Unreleased

- Add `Zonos3LocalTTSService`, which runs Zyphra's reference synthesizer in the bot process.
  It loads the release text rows and the codec decoder when the model loads, and stops
  synthesis at its next audio callback on interruption.
- Add the `local` extra and `examples/voice-zonos3-local.py`.

## 0.1.0

- Add streaming HTTP synthesis for Zyphra's ggml, sgl, and mlx ZONOS3 servers.
- Resolve voices by speaker ID or label.
- Support runtime settings updates through `TTSUpdateSettingsFrame`.
- Handle interruptions by dropping the streaming response.
- Include a voice bot example and a live-server smoke script.
