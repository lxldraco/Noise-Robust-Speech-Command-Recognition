# Recorded experiment results

These artifacts were exported from the completed real-data run `experiment_20261201_150704_784093` (December 1, 2026). They are not smoke-test results.

- `figures/`: eight original plots, including noise robustness, learning curves, confusion matrices, reference-model comparison and efficiency.
- `tables/`: original aggregate metrics, confusion-matrix counts, class distribution, run configuration, training histories, feature normalization, reference subset IDs and label order.
- `tables/run_summary.json`: the original run manifest. It also lists private/local files such as raw predictions and model weights that are deliberately not included in this repository.

The CNN experiment uses the full official held-out test split (4,890 clips per condition). Wav2Vec2 comparisons are confined to the matched reference subset (288 clips per condition).

The notebook's final discussion describes the validation imbalance, early-stopping caveat, weak unknown rejection and efficiency benchmark scope.
