"""Tests for the streaming PCM converter."""

import struct

import pytest

from pipecat_zonos3._audio import _Float32PCMStream


@pytest.mark.parametrize("width", [1, 2, 3, 5, 7])
def test_split_float32_samples(width):
    """Reassemble samples split at arbitrary positions and clip before conversion."""
    raw = struct.pack("<7f", -2, -1, -0.5, 0, 0.5, 1, 2)
    converter = _Float32PCMStream()
    pcm = b"".join(converter.convert(raw[pos : pos + width]) for pos in range(0, len(raw), width))
    converter.finish()
    assert pcm == struct.pack("<7h", -32767, -32767, -16383, 0, 16383, 32767, 32767)


def test_truncated_float32_sample():
    """Report a stream ending partway through a sample."""
    converter = _Float32PCMStream()
    assert converter.convert(b"\x00\x00") == b""
    with pytest.raises(ValueError, match="incomplete float32"):
        converter.finish()
