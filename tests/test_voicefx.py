from __future__ import annotations

import io
import wave

import numpy as np

from app.voicefx import process_wav


def make_wav(sr: int = 24000, seconds: float = 1.5) -> bytes:
    t = np.arange(int(sr * seconds)) / sr
    # A dull "voice": strong low harmonics, weak highs — the case the curve
    # is meant to brighten.
    signal = (
        0.5 * np.sin(2 * np.pi * 180 * t)
        + 0.25 * np.sin(2 * np.pi * 360 * t)
        + 0.05 * np.sin(2 * np.pi * 3000 * t)
    )
    signal *= 0.9
    pcm = (signal * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def band_energy(data: bytes, lo: float, hi: float) -> float:
    with wave.open(io.BytesIO(data), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    mask = (freqs >= lo) & (freqs < hi)
    return float(np.mean(spec[mask]))


def test_process_wav_outputs_valid_audio():
    src = make_wav()
    out = process_wav(src)
    assert out is not None
    with wave.open(io.BytesIO(out), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        duration = wf.getnframes() / wf.getframerate()
    assert 1.4 <= duration <= 1.6


def test_process_wav_brightens_the_high_band():
    src = make_wav()
    out = process_wav(src)
    assert out is not None
    lo_src = band_energy(src, 2000, 8000)
    lo_out = band_energy(out, 2000, 8000)
    assert lo_out > lo_src * 2, "curve should lift the 2-8k band"


def test_process_wav_rejects_junk():
    assert process_wav(b"not a wav") is None


def test_process_wav_rejects_8bit():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)
        wf.setframerate(24000)
        wf.writeframes(b"\x00" * 100)
    assert process_wav(buf.getvalue()) is None
