"""Save review plots and a readable summary after sequence training completes."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    result = json.loads((args.experiment / "metrics.json").read_text())
    history = json.loads((args.experiment / "history.json").read_text())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    epochs = range(1, result["epochs"] + 1)
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.plot(epochs, history[metric], label="Training")
        ax.plot(epochs, history["val_" + metric], label="Validation")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize())
        ax.legend()
    fig.savefig(args.experiment / "learning_curves.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    ConfusionMatrixDisplay(
        np.array(result["video_confusion_matrix"]), display_labels=result["classes"]
    ).plot(ax=ax, colorbar=False, xticks_rotation=30)
    ax.set_title("Held-out videos: average snippet probabilities")
    fig.savefig(args.experiment / "video_confusion_matrix.png", dpi=150)
    plt.close(fig)
    lines = [
        "# Selected-group CNN–LSTM experiment",
        "",
        f"Completed {result['epochs']} epochs with validation-loss early stopping.",
        "",
        f"Clip accuracy: {result['clip_accuracy']:.1%}. Macro F1: {result['clip_macro_f1']:.3f}.",
        f"Video accuracy: {result['video_accuracy']:.1%}. Macro F1: {result['video_macro_f1']:.3f}.",
        "",
        "| Category | Test videos | Recall | F1 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for group in result["classes"]:
        row = result["video_report"][group]
        lines.append(
            f"| {group} | {int(row['support'])} | {row['recall']:.1%} | {row['f1-score']:.3f} |"
        )
    lines += [
        "",
        "![Learning curves](learning_curves.png)",
        "",
        "![Video confusion matrix](video_confusion_matrix.png)",
        "",
        "Whole-video splits prevent overlapping snippets crossing train/validation/test. Same-library evaluation, small per-class holdouts, provisional title labels and unverified trim boundaries limit generalization claims. Bear examples are name-selected rather than visually verified.",
        "",
        "See split_manifest.csv, test_video_predictions.csv, metrics.json and preprocessing.json for the exact experiment.",
    ]
    (args.experiment / "README.md").write_text("\n".join(lines) + "\n")
    print("Saved experiment summary and plots:", args.experiment)


if __name__ == "__main__":
    main()
