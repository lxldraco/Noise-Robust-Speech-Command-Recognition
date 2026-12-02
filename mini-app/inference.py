"""Inference-only, CPU keyword spotter. Reuses v0.1 weights and feature pipeline."""
from __future__ import annotations

import io
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.fft import rfft
from scipy.io import wavfile
from scipy.signal import resample_poly

# Set the default before Keras is loaded. NumPy inference uses the same
# Keras layers and HDF5 checkpoints and is available on both Mac architectures.
os.environ.setdefault("KERAS_BACKEND", "numpy")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

ARTIFACTS = Path(__file__).resolve().parent / "models"
MODEL_NAMES = ("CNN-noise", "CNN-clean")
SR = 16_000
N_SAMPLES = SR
FRAME_LENGTH, FRAME_STEP, FFT_LENGTH, MEL_BINS = 400, 160, 512, 64
N_FRAMES = (N_SAMPLES - FRAME_LENGTH) // FRAME_STEP + 1
SHAPE = (N_FRAMES, MEL_BINS, 1)
MAX_SECONDS = 30
MAX_BYTES = 16 * 1024 * 1024
QUIET_RMS = 0.003  # heuristic, not learned or validated on microphones
DEFAULT_THRESHOLD = 0.60  # heuristic, not calibrated


@dataclass(frozen=True)
class AudioClip:
    wave: np.ndarray
    original_seconds: float
    source_rate: int
    start_seconds: float

    @property
    def rms(self) -> float:
        return float(np.sqrt(np.mean(self.wave**2)))


def prepare_wav(data: bytes) -> AudioClip:
    """Decode PCM/float WAV, downmix, resample, select the loudest 1 s or pad.

    For long recordings a 10 ms step search selects the highest-energy window;
    for <=1 s clips the notebook's right-padding behavior is preserved.
    """
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Choose a non-empty WAV file smaller than 16 MB.")
    try:
        sample_rate, raw = wavfile.read(io.BytesIO(data))
    except (ValueError, EOFError, OSError) as exc:
        raise ValueError("Could not read the recording as WAV audio.") from exc
    if sample_rate <= 0 or sample_rate > 192_000 or raw.ndim not in (1, 2):
        raise ValueError("Unsupported audio sample rate or channel layout.")
    if not len(raw) or len(raw) / sample_rate > MAX_SECONDS:
        raise ValueError("Use a recording between 0 and 30 seconds; about 1–2 seconds is ideal.")
    if raw.ndim == 2 and not (1 <= raw.shape[1] <= 8):
        raise ValueError("Unsupported number of channels.")

    # scipy represents 24-bit PCM as left-aligned int32, so full-scale division
    # works for both 24- and 32-bit files. No per-clip gain normalization.
    if np.issubdtype(raw.dtype, np.signedinteger):
        x = raw.astype(np.float32) / float(2 ** (raw.dtype.itemsize * 8 - 1))
    elif raw.dtype == np.uint8:
        x = (raw.astype(np.float32) - 128) / 128
    elif np.issubdtype(raw.dtype, np.floating):
        x = raw.astype(np.float32)
    else:
        raise ValueError("Unsupported WAV encoding.")
    if not np.isfinite(x).all():
        raise ValueError("The WAV contains invalid sample values.")
    x = np.clip(x, -1.0, 1.0)
    if x.ndim == 2:
        x = x.mean(axis=1, dtype=np.float32)
    if sample_rate != SR:
        factor = math.gcd(sample_rate, SR)
        x = resample_poly(x, SR // factor, sample_rate // factor).astype(np.float32)
    x = np.clip(x, -1.0, 1.0)
    start = 0
    if len(x) > N_SAMPLES:
        # Running squared energy makes the window selection O(n).
        energy = np.concatenate(([0.0], np.cumsum(x.astype(np.float64)**2)))
        starts = np.unique(np.append(np.arange(0, len(x) - N_SAMPLES + 1, FRAME_STEP),
                                     len(x) - N_SAMPLES))
        start = int(starts[np.argmax(energy[starts + N_SAMPLES] - energy[starts])])
    segment = x[start:start+N_SAMPLES]
    wave = np.zeros(N_SAMPLES, dtype=np.float32)
    wave[:len(segment)] = segment
    return AudioClip(wave, len(raw) / sample_rate, sample_rate, start / SR)


def mel_filterbank(min_hz: float = 80, max_hz: float = 7600) -> np.ndarray:
    """Exact triangular Mel filterbank implementation from v0.1."""
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    edges = mel_to_hz(np.linspace(hz_to_mel(min_hz), hz_to_mel(max_hz), MEL_BINS + 2))
    freqs = np.fft.rfftfreq(FFT_LENGTH, d=1 / SR)
    bank = np.zeros((len(freqs), MEL_BINS), dtype=np.float32)
    for i, (left, center, right) in enumerate(zip(edges[:-2], edges[1:-1], edges[2:])):
        bank[:, i] = np.maximum(0, np.minimum((freqs-left)/(center-left),
                                              (right-freqs)/(right-center)))
    return bank


WINDOW = np.hanning(FRAME_LENGTH).astype(np.float32)


def log_mel(wave: np.ndarray, mel: np.ndarray, log_floor: float) -> np.ndarray:
    """Same STFT, scaled power, log floor and float32 shape as the notebook."""
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim != 2 or wave.shape[1] != N_SAMPLES:
        raise ValueError("Expected (batch, 16000) audio.")
    frames = np.lib.stride_tricks.sliding_window_view(
        wave, FRAME_LENGTH, axis=1)[:, ::FRAME_STEP, :]
    spectrum = rfft(frames * WINDOW, n=FFT_LENGTH, axis=-1)
    power = (spectrum.real**2 + spectrum.imag**2) / np.sum(WINDOW**2)
    return np.log(np.maximum(power @ mel, log_floor)).astype(np.float32)[..., None]


def add_demo_noise(wave: np.ndarray, snr_db: int | None, seed: int = 542) -> np.ndarray:
    """Reproduce v0.1 Gaussian perturbation; identical noise for both models."""
    wave = np.asarray(wave, dtype=np.float32)
    if snr_db is None:
        return wave.copy()
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    noise = rng.standard_normal(N_SAMPLES, dtype=np.float32)
    noise /= max(float(np.sqrt(np.mean(noise**2))), 1e-8)
    rms = max(float(np.sqrt(np.mean(wave**2))), 0.01)
    return wave + noise * (rms * 10.0**(-float(snr_db)/20.0))


def build_cnn(n_classes: int):
    """Match the v0.1 architecture exactly; output logits, not probabilities."""
    import keras
    L = keras.layers
    inputs = L.Input(SHAPE, dtype="float32")
    x = inputs
    for filters in (16, 32, 64):
        x = L.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.Activation("relu")(x)
        x = L.MaxPooling2D(2)(x)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(.2)(x)
    outputs = L.Dense(n_classes, dtype="float32")(x)
    return keras.Model(inputs, outputs)


def display_label(label: str) -> str:
    return label.strip("_")


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    scores: tuple[tuple[str, float], ...]
    decision: str
    reason: str
    elapsed_ms: float


def make_prediction(labels, probabilities, rms, threshold=DEFAULT_THRESHOLD,
                    elapsed_ms=0.0) -> Prediction:
    """Separate raw classifier output from heuristic no-command display."""
    p = np.asarray(probabilities, dtype=np.float64)
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    if p.shape != (len(labels),) or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1):
        raise ValueError("Invalid prediction probabilities.")
    ranked = sorted(zip(labels, map(float, p)), key=lambda t: -t[1])
    top, confidence = ranked[0]
    if rms < QUIET_RMS:
        decision, reason = "No command", "Very quiet input"
    elif display_label(top) in ("silence", "unknown"):
        decision, reason = "No command", f"Model predicted {display_label(top)}"
    elif confidence < threshold:
        decision, reason = "No command", "Below demo confidence threshold"
    else:
        decision, reason = top.upper(), "Command candidate"
    return Prediction(display_label(top), confidence,
                      tuple((display_label(label), score) for label, score in ranked),
                      decision, reason, elapsed_ms)


class KeywordSpotter:
    """Loads two original checkpoints once; no dataset, training, or cloud API."""
    def __init__(self, path: Path = ARTIFACTS):
        config = json.loads((path / "config.json").read_text())
        stats = json.loads((path / "feature_stats.json").read_text())
        self.labels = tuple(json.loads((path / "labels.json").read_text()))
        self.run_id = config["run_id"]
        expected = dict(sample_rate=SR, mel_bins=MEL_BINS, frame_length=FRAME_LENGTH,
                        frame_step=FRAME_STEP, fft_length=FFT_LENGTH)
        if any(config[key] != value for key, value in expected.items()) or tuple(stats["shape"]) != SHAPE:
            raise ValueError("Model artifacts have incompatible feature dimensions.")
        if len(self.labels) != 12 or len(set(self.labels)) != 12 or not {"_silence_", "_unknown_"} <= set(self.labels):
            raise ValueError("Model artifacts have invalid labels.")
        self.mean, self.std = float(stats["mean"]), float(stats["std"])
        if not np.isfinite([self.mean, self.std]).all() or self.std <= 0:
            raise ValueError("Invalid training normalization.")
        self.mel = mel_filterbank(stats["min_hz"], stats["max_hz"])
        self.log_floor = stats["log_floor"]
        self.models = {}
        for name in MODEL_NAMES:
            model = build_cnn(len(self.labels))
            model.load_weights(str(path / f"{name}.weights.h5"))
            # Warm-up avoids conflating the first call with reported latency.
            model(np.zeros((1, *SHAPE), np.float32), training=False)
            self.models[name] = model

    def features(self, wave: np.ndarray) -> np.ndarray:
        x = log_mel(wave[None, :], self.mel, self.log_floor)
        x -= self.mean
        x /= self.std
        if not np.isfinite(x).all():
            raise ValueError("Non-finite model features.")
        return x

    def compare(self, wave: np.ndarray, original_rms: float, threshold: float):
        from keras import ops
        start = perf_counter()
        x = self.features(wave)
        features_ms = (perf_counter() - start) * 1000
        results = {}
        for name, model in self.models.items():
            start = perf_counter()
            logits = model(x, training=False)
            probabilities = ops.convert_to_numpy(ops.softmax(logits, axis=-1))[0]
            elapsed = features_ms + (perf_counter() - start) * 1000
            results[name] = make_prediction(self.labels, probabilities, original_rms,
                                            threshold, elapsed)
        return results
