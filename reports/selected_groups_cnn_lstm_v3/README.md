# Selected-group CNN–LSTM experiment

Completed 31 epochs with validation-loss early stopping.

Clip accuracy: 86.5%. Macro F1: 0.853.
Video accuracy: 88.3%. Macro F1: 0.860.

| Category | Test videos | Recall | F1 |
| --- | ---: | ---: | ---: |
| abdominal crunch | 6 | 100.0% | 1.000 |
| bear | 5 | 80.0% | 0.889 |
| elevator lunge | 4 | 100.0% | 0.727 |
| plank to pike | 7 | 100.0% | 0.824 |
| quadruped kick | 4 | 50.0% | 0.667 |
| runner lunge | 12 | 66.7% | 0.800 |
| side plank | 18 | 100.0% | 0.973 |
| skating | 4 | 100.0% | 1.000 |

![Learning curves](learning_curves.png)

![Video confusion matrix](video_confusion_matrix.png)

Whole-video splits prevent overlapping snippets crossing train/validation/test. Same-library evaluation, small per-class holdouts, provisional title labels and unverified trim boundaries limit generalization claims. Bear examples are name-selected rather than visually verified.

See split_manifest.csv, test_video_predictions.csv, metrics.json and preprocessing.json for the exact experiment.
