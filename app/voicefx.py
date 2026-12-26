"""Post-processing for the cloned voice: match the game-VO spectral balance.

The correction curve below was measured once (LTAS of ref_soft2.mp3 vs the
raw synthesis, 2026-12-10) and is applied as a zero-phase FFT gain, so it
works at any sample rate. numpy + stdlib only — the bot image needs no
ffmpeg. The gentle compressor mirrors the F2 experiment the user approved.
"""

from __future__ import annotations

import io
import logging
import wave

import numpy as np

log = logging.getLogger(__name__)

# (freq Hz, gain dB), log-spaced 60 Hz .. 16 kHz, interpolated in log-f.
_CURVE_POINTS = (
    (60.0, 0.0),
    (66.4, 0.0),
    (73.5, 0.0),
    (81.4, 5.74),
    (90.1, 5.73),
    (99.7, 5.71),
    (110.4, 5.68),
    (122.2, 5.66),
    (135.2, 5.65),
    (149.7, 5.65),
    (165.7, 5.63),
    (183.4, 5.56),
    (203.0, 5.38),
    (224.7, 5.09),
    (248.7, 4.78),
    (275.3, 4.75),
    (304.7, 4.75),
    (337.3, 4.96),
    (373.3, 4.84),
    (413.3, 4.39),
    (457.4, 3.98),
    (506.3, 3.5),
    (560.5, 3.25),
    (620.4, 4.12),
    (686.7, 3.8),
    (760.1, 2.93),
    (841.3, 2.28),
    (931.3, 2.33),
    (1030.8, 2.0),
    (1141.0, 3.02),
    (1263.0, 4.59),
    (1398.0, 4.12),
    (1547.5, 4.37),
    (1712.9, 5.14),
    (1896.0, 6.0),
    (2098.7, 6.0),
    (2323.0, 6.0),
    (2571.4, 5.56),
    (2846.3, 5.91),
    (3150.5, 6.0),
    (3487.3, 5.05),
    (3860.1, 5.91),
    (4272.8, 6.0),
    (4729.5, 6.0),
    (5235.1, 3.14),
    (5794.8, 6.0),
    (6414.2, 6.0),
    (7099.9, 6.0),
    (7858.9, 4.41),
    (8699.0, 5.99),
    (9628.9, 4.21),
    (10658.2, 3.72),
    (11797.6, 6.0),
    (13058.8, 6.0),
    (14454.8, 2.92),
    (16000.0, 2.92),
)


def _gain_at(freqs: np.ndarray) -> np.ndarray:
    points = np.asarray(_CURVE_POINTS)
    safe = np.maximum(freqs, 1.0)
    db = np.interp(np.log(safe), np.log(points[:, 0]), points[:, 1])
    return 10 ** (db / 20.0)


def _match_curve(samples: np.ndarray, sr: int) -> np.ndarray:
    n = len(samples)
    nfft = 1 << int(np.ceil(np.log2(max(n, 2))))
    spec = np.fft.rfft(samples, nfft)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    gain = _gain_at(freqs)
    gain[freqs < 60.0] = 1.0
    gain[freqs > 16000.0] = _gain_at(np.asarray([16000.0]))[0]
    return np.fft.irfft(spec * gain, nfft)[:n]


def _moving_average(x: np.ndarray, k: int) -> np.ndarray:
    k = max(1, k)
    kernel = np.ones(k) / k
    pad = k // 2
    padded = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(x)]


def _compress(samples: np.ndarray, sr: int) -> np.ndarray:
    env = _moving_average(np.abs(samples), int(sr * 0.04)) + 1e-9
    thresh = float(np.percentile(env, 60)) * 1.4
    ratio = 2.2
    comp = np.where(env > thresh, (thresh + (env - thresh) / ratio) / env, 1.0)
    comp = _moving_average(comp, int(sr * 0.02))
    return samples * comp


def process_wav(data: bytes) -> bytes | None:
    """Apply the curve + compression to 16-bit PCM wav; None means keep the
    original audio (unsupported format or a processing failure)."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            sr = wf.getframerate()
            if width != 2:
                return None
            raw = wf.readframes(wf.getnframes())
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1)
        out = _match_curve(audio, sr)
        out = _compress(out, sr)
        peak = float(np.max(np.abs(out))) if len(out) else 0.0
        if peak > 0:
            out = out / peak * 0.9
        pcm = (np.clip(out, -1.0, 1.0) * 32767).astype("<i2")
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        return buffer.getvalue()
    except Exception as exc:  # noqa: BLE001 - audio must never break a reply
        log.warning("voice post-processing failed: %s", str(exc)[:200])
        return None
