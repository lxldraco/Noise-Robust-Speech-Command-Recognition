# Noise-Robust Speech Command Recognition

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lxldraco/Noise-Robust-Speech-Command-Recognition/blob/main/notebooks/speech_command_recognition.ipynb)

A compact **keyword spotting (KWS)** experiment investigating whether additive noise augmentation improves recognition of short English speech commands. The project connects audio signal processing, lightweight deep learning, controlled evaluation, and practical inference considerations.

Inspired by **Automatic Speech Processing** coursework at the University of Tübingen, this is an individual portfolio project, not a production-ready speech recognition system.

## Interactive demo

[**Open the live demo**](https://noise-robust-speech-commands.streamlit.app/)

The [Streamlit mini app](mini-app/) compares both trained CNNs on the same browser recording or WAV upload. Add controlled noise and inspect how the two predictions change.

## Highlights

| Metric | Result |
|---|---:|
| Clean test accuracy (noise-augmented CNN) | **79.51%** |
| 0 dB SNR test accuracy (noise-augmented CNN) | **59.73%** |
| 0 dB macro-F1 improvement over clean-trained baseline | **+56.35 percentage points** |
| CNN parameters | **24,412** |
| Median CPU processing latency per recorded clip | **24.90 ms** |

These figures come from one completed real-data experiment (4,890 held-out clips per noise condition). Noise is synthetic white Gaussian noise; latency excludes recording, resampling, upload and interface/network overhead.

![Full held-out accuracy and macro-F1 under four noise conditions](results/figures/04_robustness_full_test.png)

## Project Overview

**Research question:** Can training with additive noise make a small keyword-spotting CNN more robust to noisy speech without sacrificing clean-condition performance?

The classifier recognizes ten commands (`down`, `go`, `left`, `no`, `off`, `on`, `right`, `stop`, `up`, `yes`), plus `silence` and `unknown`. Each input is a one-second mono clip at 16 kHz. This is a fixed-vocabulary classification task, not continuous speech transcription.

### Method

- **Dataset:** Google Speech Commands, via TFDS `speech_commands:0.0.3`; official train, validation and test splits.
- **Preprocessing:** fixed-length PCM, short-time Fourier transform, 64-bin log-Mel features and normalization using clean training-set statistics.
- **Models:** two identical three-block CNNs (16/32/64 filters), compared from the same initial weights; one trains on unmodified audio, the other applies white Gaussian noise to approximately half of training examples at 20, 10 or 0 dB SNR.
- **Reference:** frozen Wav2Vec2 ASR BASE 960H with greedy CTC decoding and exact transcript-to-command mapping. All three models are compared on the same stratified 288-clip subset.
- **Evaluation:** full held-out CNN accuracy, macro-F1, per-class scores, confusion matrices, and a same-host CPU latency benchmark.

| Split | Number of clips |
|---|---:|
| Train (capped to 1,800 per class) | 20,468 |
| Validation (full) | 10,102 |
| Test (full) | 4,890 |
| Matched reference subset | 288 |

### Experiment settings

| Setting | Value |
|---|---|
| Input feature shape | 98 × 64 × 1 |
| Model parameters | 24,412 |
| Optimizer / learning rate | Adam / 0.001 |
| Maximum epochs | 12 |
| Checkpoint selection | Lowest clean validation loss; early-stopping patience 3 |
| Random seed | 42 |
| Test conditions | Clean, 20, 10, 0 dB SNR |

## Results

### 1. Full held-out CNN benchmark

| Test condition | CNN-clean accuracy | CNN-noise accuracy | CNN-clean macro-F1 | CNN-noise macro-F1 |
|---|---:|---:|---:|---:|
| Clean | 51.74% | **79.51%** | 48.41% | **77.79%** |
| 20 dB | 28.40% | **75.56%** | 22.78% | **73.42%** |
| 10 dB | 9.80% | **72.02%** | 3.85% | **69.68%** |
| 0 dB | 8.34% | **59.73%** | 1.28% | **57.63%** |

Noise augmentation is associated with stronger results across all four test conditions in this run. At 0 dB, the clean-trained model predicts every clip as silence, whereas the augmented model retains useful command discrimination.

However, the clean-trained model stopped after five epochs (selected checkpoint: epoch 2), while the augmented model trained for twelve (selected checkpoint: epoch 12). The validation set is also heavily skewed toward unknown words. The gains therefore cannot be attributed entirely to augmentation independently of checkpoint selection and training duration.

### 2. Matched Wav2Vec2 reference (288 clips)

![Matched-subset model comparison](results/figures/07_robustness_reference_subset.png)

The compact augmented CNN performs best in this specific comparison against a frozen general-purpose ASR system mapped to commands. This is not a comparison with a fine-tuned Wav2Vec2 keyword spotter and must not be interpreted as general superiority over ASR models.

### 3. Efficiency

| Model | Parameters | CPU p50 latency | CPU p90 latency |
|---|---:|---:|---:|
| CNN-clean | 24,412 | 24.09 ms | 25.17 ms |
| CNN-noise | 24,412 | 24.90 ms | 28.97 ms |
| Wav2Vec2-ASR | 94,393,245 | 293.00 ms | 322.21 ms |

The benchmark uses 20 clips following warm-up on the same Colab host. CNN latency includes log-Mel preprocessing and inference; Wav2Vec2 includes ASR and transcript mapping.

![Parameter count, raw weight storage and CPU latency](results/figures/08_efficiency.png)

### 4. Error analysis

The most important deployment weakness is **unknown-word rejection**: CNN-noise recognizes only 15.44% of unknown clips on clean test audio and 1.23% at 0 dB. A practical demo needs explicit rejection behavior and independent microphone testing before using predictions to trigger actions.

See the [confusion matrices](results/figures/05_confusion_matrices.png), [learning curves](results/figures/03_learning_curves.png), and [per-class metrics](results/tables/cnn_full_test_per_class.csv) for detail.

## How to Run

The experiment is designed for Google Colab.

1. Open the [notebook](notebooks/speech_command_recognition.ipynb) using the Colab badge.
2. Select an available accelerator. TPU is supported; the recorded run used the default CPU/GPU strategy (one replica), not TPU.
3. Start with `SMOKE_TEST=True` to run a synthetic integration check without corpus or pretrained model download. Do not treat synthetic scores as experimental results.
4. Reset the runtime, set `SMOKE_TEST=False`, and run all cells for the real experiment. Set `RUN_WAV2VEC2=False` if you only need the CNN benchmark. The dataset download and preparation require several gigabytes of free storage.
5. The public notebook defaults to local Colab output storage under `/content/speech_results`. To persist a new run to Google Drive, set `SAVE_TO_DRIVE=True` and point `PROJECT_DIR` to an existing folder you own.

The notebook includes audio/SNR unit checks, deterministic-noise checks, finite-value and shape assertions, held-out coverage checks, and final artifact integrity checks. The recorded real-data run passed these checks.

## Repository Structure

```text
.
├── README.md
├── notebooks/
│   └── speech_command_recognition.ipynb
├── results/
│   ├── README.md
│   ├── figures/
│   └── tables/
├── mini-app/
│   ├── app.py
│   ├── inference.py
│   ├── models/
│   ├── tests/
│   └── requirements.txt
├── .streamlit/
│   └── config.toml
├── requirements.txt
└── .gitignore
```

The notebook contains the experiment and recorded textual outputs. The results directory contains exported figures and aggregate CSV/JSON artifacts. The mini app includes the two original CNN checkpoints and the feature metadata needed for inference.

## Limitations and Next Steps

- A single experimental seed and synthetic Gaussian noise only.
- Validation class imbalance and early stopping limit causal interpretation of the comparison.
- Weak open-set rejection; accuracy alone is insufficient for voice control.
- The efficiency measurements are host-specific, not browser end-to-end latency.
- Future experiments: matched training duration, validation macro-F1, multiple seeds and realistic environmental noise.

## Technical Stack

Python · TensorFlow / Keras · TensorFlow Datasets · NumPy · SciPy · pandas · scikit-learn · Matplotlib · PyTorch / torchaudio · Google Colab

## References

- Warden, P. (2018). [Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition](https://arxiv.org/abs/1804.03209).
- [TensorFlow Datasets: Speech Commands](https://www.tensorflow.org/datasets/catalog/speech_commands).
- Baevski et al. (2020). [wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](https://arxiv.org/abs/2006.11477).
