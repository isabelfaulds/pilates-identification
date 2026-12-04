# Selected-group CNN–LSTM experiment

Completed 24 epochs with validation-loss early stopping.

Clip accuracy: 92.9%. Macro F1: 0.934.
Video accuracy: 95.2%. Macro F1: 0.953.

| Category | Test videos | Recall | F1 |
| --- | ---: | ---: | ---: |
| abdominal crunch | 3 | 100.0% | 1.000 |
| bear | 5 | 100.0% | 0.909 |
| elevator lunge | 4 | 100.0% | 1.000 |
| quadruped kick | 4 | 75.0% | 0.857 |
| side plank | 5 | 100.0% | 1.000 |

![Learning curves](learning_curves.png)

![Video confusion matrix](video_confusion_matrix.png)

Whole-video splits prevent overlapping snippets crossing train/validation/test. Same-library evaluation, small per-class holdouts, provisional title labels and unverified trim boundaries limit generalization claims. Bear examples are name-selected rather than visually verified.

See split_manifest.csv, test_video_predictions.csv, metrics.json and preprocessing.json for the exact experiment.
