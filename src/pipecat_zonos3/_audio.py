"""Convert ZONOS3 float32 audio to the PCM16 Pipecat expects."""

import numpy as np

SAMPLE_RATE = 44100


def _pcm16(samples: np.ndarray) -> bytes:
    """Clip, scale and encode mono samples as little-endian PCM16."""
    return (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()


class _Float32PCMStream:
    """Convert little-endian float32 bytes while retaining split samples."""

    def __init__(self):
        self._carry = b""

    def convert(self, data: bytes) -> bytes:
        """Return PCM16 for all complete samples received so far."""
        data = self._carry + data
        end = len(data) - len(data) % 4
        self._carry = data[end:]
        return _pcm16(np.frombuffer(data, dtype="<f4", count=end // 4))

    def finish(self):
        """Check that the stream ended on a complete float32 sample."""
        if self._carry:
            raise ValueError("ZONOS3 returned an incomplete float32 sample")
