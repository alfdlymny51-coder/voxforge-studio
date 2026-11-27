"""Speaker encoder: extracts 256-dim d-vector speaker embeddings and pitch/timbre profiles."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def extract_speaker_embedding(waveform: np.ndarray, sample_rate: int = 22050) -> Dict[str, object]:
    """Extract a normalized 256-dim speaker embedding + fundamental frequency (F0) & spectral centroid."""
    if len(waveform) < 512:
        waveform = np.pad(waveform, (0, 512 - len(waveform)))

    # Compute framed FFT spectral features to derive a deterministic 256-dim speaker d-vector
    hop = 256
    n_fft = 512
    n_frames = max(1, (len(waveform) - n_fft) // hop)
    window = np.hanning(n_fft).astype(np.float32)

    spectra = []
    for i in range(min(n_frames, 400)):
        frame = waveform[i * hop : i * hop + n_fft] * window
        mag = np.abs(np.fft.rfft(frame)) + 1e-7
        spectra.append(np.log(mag))

    spec_mat = np.stack(spectra, axis=0)  # (T, 257)
    mean_spec = np.mean(spec_mat[:, :256], axis=0)
    std_spec = np.std(spec_mat[:, :256], axis=0)

    # Combine mean and variance statistics into 256-dim d-vector
    raw_vec = (0.7 * mean_spec) + (0.3 * std_spec)
    norm = float(np.linalg.norm(raw_vec)) + 1e-8
    embedding = (raw_vec / norm).astype(np.float32)

    # Estimate fundamental frequency F0 via autocorrelation on voiced segment
    seg = waveform[: min(len(waveform), sample_rate * 2)]
    f0_hz = estimate_f0(seg, sample_rate)

    # Spectral centroid (timbre brightness)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)[:256]
    mag_mean = np.exp(mean_spec)
    centroid_hz = float(np.sum(freqs * mag_mean) / (np.sum(mag_mean) + 1e-8))

    return {
        "embedding": embedding.tolist(),
        "f0_hz": round(f0_hz, 2),
        "spectral_centroid_hz": round(centroid_hz, 2),
    }


def estimate_f0(audio: np.ndarray, sample_rate: int = 22050) -> float:
    """Autocorrelation-based F0 estimation constrained to human vocal range (75Hz - 350Hz)."""
    if len(audio) < 1024:
        return 145.0
    frame = audio[:2048] - np.mean(audio[:2048])
    corr = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
    min_lag = max(1, int(sample_rate / 350.0))
    max_lag = min(len(corr) - 1, int(sample_rate / 75.0))
    if max_lag <= min_lag:
        return 145.0
    peak_lag = int(np.argmax(corr[min_lag:max_lag])) + min_lag
    return float(sample_rate / max(peak_lag, 1))


def average_embeddings(embeddings: List[List[float]]) -> List[float]:
    """Compute L2-normalized centroid of multiple speaker embeddings."""
    if not embeddings:
        return [0.0] * 256
    mat = np.array(embeddings, dtype=np.float32)
    centroid = np.mean(mat, axis=0)
    norm = float(np.linalg.norm(centroid)) + 1e-8
    return (centroid / norm).tolist()


def cosine_similarity(a: List[float], b: List[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = (float(np.linalg.norm(va)) * float(np.linalg.norm(vb))) + 1e-8
    return round(float(np.dot(va, vb) / denom), 4)
