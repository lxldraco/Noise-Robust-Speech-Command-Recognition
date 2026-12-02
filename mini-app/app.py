"""Streamlit portfolio demo for v0.1 noise-robust keyword spotting."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from inference import (ARTIFACTS, DEFAULT_THRESHOLD, SR, KeywordSpotter,
                       add_demo_noise, prepare_wav)

st.set_page_config(page_title="Speech Command Recognition", page_icon="🎙️",
                   layout="wide")

@st.cache_resource(show_spinner="Loading trained CNN checkpoints…")
def get_spotter():
    return KeywordSpotter()

st.title("🎙️ Speech Command Recognition")
st.caption("v0.2 · Mini App  /  Noise-robust keyword spotting")
st.markdown("**Speak one short English command.** Compare two compact neural networks "
            "trained with and without noise augmentation.")
st.info("**Supported commands:** down · go · left · no · off · on · right · stop · up · yes")

with st.sidebar:
    st.header("Demo settings")
    noise = st.select_slider("Added white noise", options=["None", "20 dB", "10 dB", "0 dB"],
                             value="None", help="Artificial Gaussian noise, not the room's measured SNR.")
    threshold = st.slider("Command confidence threshold", 0.0, 1.0,
                          float(DEFAULT_THRESHOLD), 0.05,
                          help="Demo heuristic only; not calibrated or validated.")
    st.caption("Same clip and same noise realization for both CNNs. "
               "The model does not transcribe sentences or trigger actions.")

recognize, benchmark = st.tabs(["Live recognition", "Experiment results"])
with recognize:
    st.subheader("1. Record a command")
    st.caption("Allow microphone access when prompted. Start recording, say one command, "
               "then stop. Aim for 1–2 seconds. Microphone requires HTTPS or localhost.")
    source = st.radio("Audio source", ["Microphone", "WAV file"], horizontal=True)
    if source == "Microphone":
        audio = st.audio_input("Record your voice", sample_rate=SR, key="microphone")
    else:
        audio = st.file_uploader("Upload a short WAV recording", type=["wav"], key="wav")
    st.caption("Audio is processed by the Streamlit server in memory; this app does not save recordings or call an external recognition API.")

    if audio is None:
        st.info("Record or upload a clip to see the predictions.")
    else:
        try:
            clip = prepare_wav(audio.getvalue())
            snr = None if noise == "None" else int(noise.split()[0])
            wave = add_demo_noise(clip.wave, snr)
            results = get_spotter().compare(wave, clip.rms, threshold)
        except (ValueError, OSError, RuntimeError) as exc:
            st.error(f"Cannot process audio or load model artifacts: {exc}")
        else:
            st.subheader("2. Recognition results")
            primary, baseline = st.columns(2)
            for column, model_name, title in (
                (primary, "CNN-noise", "Noise-trained CNN · recommended"),
                (baseline, "CNN-clean", "Clean-trained CNN · baseline"),
            ):
                p = results[model_name]
                with column:
                    with st.container(border=True):
                        st.caption(title)
                        st.metric("Detected command", p.decision)
                        st.write(f"Raw top class: **{p.label}** · {p.confidence:.1%}")
                        st.progress(float(p.confidence))
                        st.caption(f"{p.reason} · {p.elapsed_ms:.1f} ms CPU feature + inference")
                        st.markdown("**Top 3 model scores**")
                        for label, score in p.scores[:3]:
                            st.write(f"{label}  ·  {score:.1%}")
                            st.progress(float(score))
            st.caption("Softmax scores are uncalibrated. A high score is not a guarantee of correct recognition; "
                       "unknown-word rejection is a known weakness.")
            st.subheader("3. Audio sent to the models")
            # Reduce waveform display density; inference receives all 16,000 samples.
            waveform = pd.DataFrame({"Time (s)": np.arange(0, SR, 16) / SR,
                                     "Original": clip.wave[::16],
                                     "Model input": wave[::16]}).set_index("Time (s)")
            st.line_chart(waveform[["Original"]] if snr is None else waveform,
                          height=190, y_label="Amplitude")
            st.caption(f"Original: {clip.original_seconds:.2f} s at {clip.source_rate:,} Hz · "
                       f"Selected 1 s window starts at {clip.start_seconds:.2f} s · "
                       f"Input: 16 kHz mono · added noise: {noise}")
            if snr is not None:
                # Clipping is for playback only. Model input uses the unclipped mixture.
                st.audio(np.clip(wave, -1, 1), sample_rate=SR)
                st.caption("Playback is clipped to the valid audio range; the model sees the original unclipped noise mixture.")

with benchmark:
    st.subheader("Held-out Speech Commands benchmark")
    try:
        metrics = pd.read_csv(ARTIFACTS / "cnn_full_test_metrics.csv")
        assert len(metrics) == 8 and (metrics["n"] == 4890).all()
        conditions = ["Clean", "20 dB", "10 dB", "0 dB"]
        acc = metrics.pivot(index="condition", columns="model", values="accuracy").reindex(conditions)
        f1 = metrics.pivot(index="condition", columns="model", values="macro_f1").reindex(conditions)
        a,b,c = st.columns(3)
        a.metric("Noise CNN · clean accuracy", f"{acc.loc['Clean','CNN-noise']:.2%}")
        b.metric("Noise CNN · 0 dB accuracy", f"{acc.loc['0 dB','CNN-noise']:.2%}")
        c.metric("CNN parameters", "24,412")
        st.markdown("**Accuracy by test noise level (%)**")
        st.bar_chart(acc * 100, sort=False, stack=False, y_label="Accuracy (%)")
        st.markdown("**Macro-F1 by test noise level (%)**")
        st.bar_chart(f1 * 100, sort=False, stack=False, y_label="Macro-F1 (%)")
        with st.expander("Full benchmark data"):
            view = metrics.copy()
            view["accuracy"] = view["accuracy"].map("{:.2%}".format)
            view["macro_f1"] = view["macro_f1"].map("{:.2%}".format)
            st.dataframe(view, hide_index=True)
    except (OSError, KeyError, ValueError, AssertionError) as exc:
        st.error(f"Benchmark artifacts unavailable: {exc}")
    st.markdown("**Interpretation.** Both CNNs use the same architecture. The noise-trained "
                "checkpoint performs better in this run on every held-out noise condition.")
    st.warning("These are v0.1 offline results (4,890 clips per condition), not microphone accuracy. "
               "The clean checkpoint stopped earlier, and the validation class distribution differs "
               "from the test set. Out-of-vocabulary rejection is weak; this is a portfolio proof of concept.")
    st.caption("Source: TFDS Speech Commands 0.0.3 · experiment_20261201_150704_784093")

st.divider()
st.caption("ASP Project 05 · Compact CNNs / Log-Mel features / Gaussian noise augmentation · v0.2")
