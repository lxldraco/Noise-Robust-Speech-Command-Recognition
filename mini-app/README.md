# Speech Command Recognition — v0.2 Mini App

A CPU-only, Streamlit keyword-spotting portfolio demo built from the **completed v0.1
Speech Commands experiment** (ASP Project 05). This version adds interaction; it
does not retrain the models or claim new accuracy results.

## Quick start

Use Python 3.12 and run these commands from the repository root. The app runs
both trained CNNs with the Keras NumPy CPU backend. JAX supplies its
convolution operations.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r mini-app/requirements.txt
python -m streamlit run mini-app/app.py
```

Open the Local URL shown by Streamlit (usually http://localhost:8501).
On a remote host use an **HTTPS** URL, because browsers normally require a secure
context for microphone capture. Grant microphone permission when prompted.
The browser sends recordings to the Streamlit server for inference.

## Streamlit Community Cloud

Deploy `mini-app/app.py` from the `main` branch and select Python 3.12 in
Advanced settings. Community Cloud loads `mini-app/requirements.txt` and the
repository's `.streamlit/config.toml`. Both checkpoints ship with the app, and
it runs without secrets, a GPU, or a dataset download.

## Demo (60–90 seconds)

1. Select **Microphone**. Click the microphone recording control, say one English
   command, stop recording (aim for 1–2 seconds).
2. The noise-trained network and clean-trained baseline automatically classify the
   same clip, displaying the candidate command, raw top class, three highest
   softmax scores, and CPU feature/inference latency.
3. Switch **Added white noise** from None to 10 or 0 dB. Both models receive the
   exact same deterministic Gaussian perturbation of your recording.
4. Open **Experiment results** for the measured full-test accuracy and macro-F1
   comparison. CNN-noise: 79.51% clean and 59.73% at 0 dB in the v0.1 run.

Supported: down, go, left, no, off, on, right, stop, up, yes; the trained network
also outputs silence and unknown. This is keyword spotting, not continuous ASR.
WAV file upload is a fallback when a microphone is unavailable.

## Architecture / implementation

| File | Responsibility |
|---|---|
| `app.py` | Native browser microphone widget, optional WAV upload, controls, prediction cards, waveform and benchmark views |
| `inference.py` | WAV decoding, mono conversion, 16 kHz resampling, one-second selection, exact v0.1 log-Mel features and normalization, CPU CNN loading and inference, demo rejection |
| `models/` | Original v0.1 CNN-clean and CNN-noise HDF5 weights, label order, experiment configuration, clean-training feature statistics, full-test metrics CSV |
| `tests/test_inference.py` | Audio processing, SNR, probability shape/rejection, real-checkpoint loading and inference |
| `tests/test_app.py` | Streamlit AppTest simulated recording and upload, noise-switch, rejection, benchmark and error handling |
| `requirements.txt` | Streamlit, Keras with the NumPy backend, JAX CPU and audio-processing dependencies |
| `../.streamlit/config.toml` | Theme and upload limit |

Input: browser WAV → downmix → 16 kHz → 1 s (right-pad if shorter; select the
highest-energy one-second window if longer) → optionally add noise → 98 × 64 × 1
log-Mel → v0.1 clean-train mean/std normalization → 24,412-parameter CNN → softmax.
CNN logits are mapped using the original label order from `labels.json`.
Both model weights are reused unchanged from `experiment_20261201_150704_784093`.

The demo labels a clip "No command" when the original waveform is very quiet,
the raw top class is silence/unknown, or the top score is below the adjustable
threshold (default 0.60). The gate is heuristic, **not calibrated**. It does not
guarantee out-of-vocabulary rejection. Artificial noise is a controlled
perturbation, not a measurement of ambient noise. For near-silence the nominal
noise calculation uses the v0.1 RMS floor, and the original quiet gate prevents
artificial noise alone generating a displayed command.

Browser microphone audio is sent to the Streamlit server for in-memory
processing. The app does not intentionally persist recordings, use continuous
listening, or call third-party recognition APIs. Serve only over localhost or
HTTPS; under remote hosting, the server necessarily receives the audio.

## Tests

```bash
PYTHONPATH=mini-app python -m unittest discover -s mini-app/tests -v
```

Verification on 2026-12-01:
- Original notebook feature and deterministic noise parity: exact numerical
  equality for None, 20, 10 and 0 dB on a fixed PCM fixture.
- Streamlit server startup: health endpoint HTTP 200 / ok.
- 11 automated tests: real weights and preprocessing, two-model inference,
  simulated microphone WAV submission, noise changes, quiet clips, clearing
  recording, file submission, incorrect WAV, benchmark display.
- Browser permission / actual physical microphone: **not verified** here.
  The executor has no working Chromium binary; AppTest exercised recording-widget
  payload and app logic, not the browser permission dialog. On the target
  browser, grant mic permission, record "yes", then try silence and an unknown word.

macOS installation update on 2026-12-02:

- The previous requirements pinned the Linux TensorFlow CPU package. App
  inference now uses the Keras NumPy CPU backend with the same HDF5 checkpoints.
- Across 56 comparisons using both models and four noise conditions, all top
  classes matched TensorFlow. The largest absolute probability difference was
  approximately 0.00000048.
- Dependency resolution with binary wheels passed for Python 3.12 on macOS 12
  for Apple Silicon and Intel. The app tests ran on Linux.

The original v0.1 measurements are from 4,890 held-out test clips per condition;
they are not estimates of accuracy on a new microphone. In v0.1 the clean
checkpoint stopped earlier than the noise-trained checkpoint, validation/test
class distributions differ, and unknown-word recall is weak. These limitations
are noted in the UI and should be mentioned in interviews. This is a proof of
concept, not a production command-control system.
