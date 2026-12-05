"""Adapt the original ASP models to the Streamlit UI event contract.

The engine and checkpoints live in the repository's mini-app directory.
One SpeechSession retains only the current prepared clip in memory.
"""

from __future__ import annotations

import base64
import binascii
import logging
import math
import sys
from pathlib import Path
from threading import Lock
from typing import Callable

import numpy as np

MODEL_APP = Path(__file__).resolve().parents[1] / "mini-app"
if str(MODEL_APP) not in sys.path:
    sys.path.insert(0, str(MODEL_APP))

from inference import MAX_BYTES, SR, AudioClip, KeywordSpotter, add_demo_noise, prepare_wav

LOGGER = logging.getLogger(__name__)
MAX_ENCODED_BYTES = 4 * ((MAX_BYTES + 2) // 3)
NOISE_LEVELS = (None, 20, 10, 0)
WAVEFORM_BINS = 256


class InputError(ValueError):
    """A validation error that the UI can safely present to the visitor."""


def parse_settings(request: dict) -> tuple[int | None, float]:
    snr = request.get("noise")
    threshold = request.get("threshold")
    if snr is not None and (type(snr) is not int or snr not in NOISE_LEVELS):
        raise InputError("Choose None, 20 dB, 10 dB, or 0 dB for added noise.")
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise InputError("Choose a confidence threshold between 0 and 1.")
    return snr, float(threshold)


def decode_clip(encoded: object) -> AudioClip:
    if not isinstance(encoded, str) or not 0 < len(encoded) <= MAX_ENCODED_BYTES:
        raise InputError("Choose a non-empty WAV file up to 16 MB.")
    try:
        wav = base64.b64decode(encoded, validate=True)
        return prepare_wav(wav)
    except (binascii.Error, UnicodeError) as exc:
        raise InputError("The audio payload is invalid.") from exc
    except ValueError as exc:
        raise InputError(str(exc)) from exc


def waveform_bins(wave: np.ndarray) -> list[float]:
    """Return min/max pairs across one second so the plot keeps transients."""
    return [
        float(extreme)
        for block in np.array_split(wave, WAVEFORM_BINS)
        for extreme in (block.min(), block.max())
    ]


class SpeechBackend:
    """Share one warmed pair of checkpoints across Streamlit sessions."""

    def __init__(self) -> None:
        self.spotter = KeywordSpotter()
        self.lock = Lock()

    def compare(self, clip: AudioClip, snr: int | None, threshold: float) -> dict:
        model_input = add_demo_noise(clip.wave, snr)
        with self.lock:
            predictions = self.spotter.compare(model_input, clip.rms, threshold)
        return {
            "models": {
                name: {
                    "decision": prediction.decision,
                    "label": prediction.label,
                    "reason": prediction.reason,
                    "confidence": prediction.confidence,
                    "elapsed_ms": round(prediction.elapsed_ms, 1),
                    "scores": list(prediction.scores[:3]),
                }
                for name, prediction in predictions.items()
            },
            "waveform": {
                "original": waveform_bins(clip.wave),
                "mixed": waveform_bins(model_input) if snr is not None else None,
                "duration": clip.original_seconds,
                "sample_rate": clip.source_rate,
                "start": clip.start_seconds,
                "model_sample_rate": SR,
            },
        }


class SpeechSession:
    """Handle a new clip or reuse the current clip when settings change."""

    def __init__(self) -> None:
        self.clip: AudioClip | None = None
        self.clip_id: str | None = None
        self.response: dict | None = None

    def handle(self, request: object, load_backend: Callable[[], SpeechBackend]) -> None:
        if not isinstance(request, dict):
            return
        request_id = request.get("id")
        if not isinstance(request_id, str) or not 0 < len(request_id) <= 64:
            return

        clip_id = request.get("clip_id")
        response = {"id": request_id}
        try:
            if not isinstance(clip_id, str) or not 0 < len(clip_id) <= 64:
                raise InputError("Select or record an audio clip.")
            snr, threshold = parse_settings(request)
            if "audio" in request:
                self.clip, self.clip_id = None, None
                self.clip = decode_clip(request["audio"])
                self.clip_id = clip_id
            if self.clip is None or self.clip_id != clip_id:
                raise InputError("This clip expired. Please record or upload it again.")
            response.update(load_backend().compare(self.clip, snr, threshold))
            response["noise"] = snr
        except InputError as exc:
            response["error"] = str(exc)
        except Exception:
            LOGGER.exception("Speech command inference failed")
            response["error"] = "Could not run the recognition models. Please try again."
        self.response = response
