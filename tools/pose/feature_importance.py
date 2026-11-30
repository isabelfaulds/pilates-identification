"""Exploratory sequence-preserving validation importance for LSTM and forest."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .train_lstm import ROOT, VALUE_COLUMNS, load_videos, build_arrays, transform
    from .features import ANGLE_JOINTS
else:
    from train_lstm import ROOT, VALUE_COLUMNS, load_videos, build_arrays, transform
    from features import ANGLE_JOINTS

STATS = ["mean", "std", "min", "max", "valid_fraction"]


def feature_family(name):
    if "_velocity_" in name:
        return "angle_change_per_second"
    if "_mean_" in name and "_lag_" in name:
        return "lagged_averages"
    if "_mean_" in name:
        return "trailing_averages"
    if "_lag_" in name:
        return "lagged_angles"
    return "joint_angles"


def groups():
    result = {
        "feature": {name: [i] for i, name in enumerate(VALUE_COLUMNS)},
        "joint": {},
        "family": {},
    }
    for i, name in enumerate(VALUE_COLUMNS):
        joint = next(joint for joint in ANGLE_JOINTS if name.startswith(joint + "_"))
        result["joint"].setdefault(joint, []).append(i)
        result["family"].setdefault(feature_family(name), []).append(i)
    return result


def permute_sequence(inputs, indices, permutation):
    """Move complete value/validity trajectories together, keeping time order."""
    total_features = inputs.shape[-1] // 2
    channels = list(indices) + [i + total_features for i in indices]
    result = inputs.copy()
    result[:, :, channels] = inputs[permutation][:, :, channels]
    return result


def summarize_windows(values):
    """Five window statistics per numeric feature; no fitted preprocessing."""
    valid = np.isfinite(values)
    count = valid.sum(axis=1)
    mean = np.where(valid, values, 0).sum(axis=1) / np.maximum(count, 1)
    variance = np.where(valid, (values - mean[:, None, :]) ** 2, 0).sum(
        axis=1
    ) / np.maximum(count, 1)
    low = np.min(np.where(valid, values, np.inf), axis=1)
    high = np.max(np.where(valid, values, -np.inf), axis=1)
    std = np.sqrt(variance)
    for statistic in (mean, std, low, high):
        statistic[count == 0] = np.nan
    return np.stack([mean, std, low, high, count / values.shape[1]], axis=-1).reshape(
        len(values), -1
    )


def fit_summary_imputer(values):
    return np.array(
        [
            np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else 0.0
            for column in values.T
        ]
    )


def permutation_scores(
    inputs,
    labels,
    predictor,
    feature_groups,
    repeats=20,
    seed=42,
    sequence=True,
    class_ids=None,
):
    from sklearn.metrics import accuracy_score, f1_score

    baseline_predictions = predictor(inputs)
    if class_ids is None:
        class_ids = np.unique(np.concatenate([labels, baseline_predictions]))
    baseline_f1 = f1_score(
        labels, baseline_predictions, labels=class_ids, average="macro", zero_division=0
    )
    baseline_accuracy = accuracy_score(labels, baseline_predictions)
    rng = np.random.default_rng(seed)
    permutations = [rng.permutation(len(inputs)) for _ in range(repeats)]
    rows = []
    for category, category_groups in feature_groups.items():
        for name, indices in category_groups.items():
            shuffled = []
            for permutation in permutations:
                if sequence:
                    shuffled.append(permute_sequence(inputs, indices, permutation))
                else:
                    columns = [
                        i * len(STATS) + offset
                        for i in indices
                        for offset in range(len(STATS))
                    ]
                    changed = inputs.copy()
                    changed[:, columns] = inputs[permutation][:, columns]
                    shuffled.append(changed)
            predicted = predictor(np.concatenate(shuffled)).reshape(
                repeats, len(inputs)
            )
            f1_drops = [
                baseline_f1
                - f1_score(
                    labels, p, labels=class_ids, average="macro", zero_division=0
                )
                for p in predicted
            ]
            accuracy_drops = [
                baseline_accuracy - accuracy_score(labels, p) for p in predicted
            ]
            rows.append(
                {
                    "group_type": category,
                    "group": name,
                    "numeric_features_in_group": len(indices),
                    "baseline_macro_f1": float(baseline_f1),
                    "baseline_accuracy": float(baseline_accuracy),
                    "mean_macro_f1_drop": float(np.mean(f1_drops)),
                    "std_macro_f1_drop": float(np.std(f1_drops)),
                    "mean_accuracy_drop": float(np.mean(accuracy_drops)),
                    "repeats": repeats,
                }
            )
        print("Scored", category, len(category_groups), "groups", flush=True)
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "data/processed/landmarks.csv"
    )
    parser.add_argument(
        "--experiment",
        type=Path,
        default=ROOT / "data/processed/experiments/lstm_pilot_v2",
    )
    parser.add_argument(
        "--classes", type=Path, default=ROOT / "config/pose_classes.json"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/processed/experiments/lstm_pilot_v2/feature_importance",
    )
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("Use at least two permutation repeats")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a fresh output folder")
    metadata = json.loads((args.experiment / "preprocessing.json").read_text())
    if metadata["value_columns"] != VALUE_COLUMNS:
        parser.error("Feature schema changed since training")
    import hashlib

    if hashlib.sha256(args.input.read_bytes()).hexdigest() != metadata["input_sha256"]:
        parser.error("Landmark input differs from the training run")
    configuration = json.loads(args.classes.read_text())
    if configuration["classes"] != metadata["classes"]:
        parser.error("Class order changed since training")
    videos = load_videos(args.input, configuration["exercise_to_class"])
    manifest = json.loads((args.experiment / "split_manifest.json").read_text())
    raw = {}
    labels = {}
    for split in ("train", "validation", "test"):
        raw[split], labels[split], _ = build_arrays(
            videos, manifest, metadata["classes"], split, seed=metadata["seed"]
        )
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score

    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    model = keras.models.load_model(args.experiment / "model.keras")
    scaled = {
        key: transform(value, np.array(metadata["mean"]), np.array(metadata["scale"]))
        for key, value in raw.items()
    }
    forest_data = {key: summarize_windows(value) for key, value in raw.items()}
    fill = fit_summary_imputer(forest_data["train"])
    forest_data = {
        key: np.where(np.isfinite(value), value, fill)
        for key, value in forest_data.items()
    }
    forest = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=metadata["seed"],
        n_jobs=2,
    )
    forest.fit(forest_data["train"], labels["train"])
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, inputs, predictor, sequence in [
        (
            "LSTM",
            scaled["validation"],
            lambda x: model(x, training=False).numpy().argmax(axis=1),
            True,
        ),
        ("RandomForest", forest_data["validation"], forest.predict, False),
    ]:
        print("Scoring", name, "on", len(inputs), "validation chunks", flush=True)
        scored = permutation_scores(
            inputs,
            labels["validation"],
            predictor,
            groups(),
            args.repeats,
            metadata["seed"],
            sequence,
            class_ids=np.arange(len(metadata["classes"])),
        )
        rows.extend({"model": name, **row} for row in scored)
    rows.sort(
        key=lambda row: (row["model"], row["group_type"], -row["mean_macro_f1_drop"])
    )
    write_csv(args.output / "permutation_importance.csv", rows)
    impurity = forest.feature_importances_.reshape(len(VALUE_COLUMNS), len(STATS))
    impurity_rows = [
        {"feature": name, "summed_impurity_importance": float(impurity[i].sum())}
        for i, name in enumerate(VALUE_COLUMNS)
    ]
    impurity_rows.sort(key=lambda row: -row["summed_impurity_importance"])
    write_csv(args.output / "forest_impurity_importance.csv", impurity_rows)
    comparison = {}
    for name, data, predictor in [
        ("LSTM", scaled, lambda x: model(x, training=False).numpy().argmax(axis=1)),
        ("RandomForest", forest_data, forest.predict),
    ]:
        comparison[name] = {}
        for split in ("validation", "test"):
            prediction = predictor(data[split])
            comparison[name][split] = {
                "accuracy": float(accuracy_score(labels[split], prediction)),
                "macro_f1": float(
                    f1_score(
                        labels[split],
                        prediction,
                        labels=np.arange(len(metadata["classes"])),
                        average="macro",
                        zero_division=0,
                    )
                ),
            }
    summary = {
        "method": "validation permutation importance; complete trajectories/statistic groups moved between snippets",
        "evaluation_split": "validation",
        "evaluation_chunks": len(labels["validation"]),
        "permutation_repeats": args.repeats,
        "seed": metadata["seed"],
        "baseline_metrics": comparison,
        "forest_settings": {
            "trees": 300,
            "min_samples_leaf": 3,
            "class_weight": "balanced",
        },
        "forest_inputs": "mean, std, min, max, and valid fraction per numeric feature; train-only median imputation",
        "lstm_inputs": "same saved model and training-only preprocessing; value and validity channels permuted together",
        "cautions": [
            "Nine validation snippets and same recordings: rankings are exploratory, not stable population estimates.",
            "Correlated angles/lags/averages can substitute for each other; group scores are not additive.",
            "Permutations can create implausible combinations; importance is model reliance, not causality.",
            "Std across permutations is not a confidence interval over people or recordings.",
            "Forest impurity importance is training-based and can favor continuous/high-cardinality features.",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for kind in ("joint", "family"):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
        for ax, name in zip(axes, ("LSTM", "RandomForest")):
            selected = [
                row
                for row in rows
                if row["model"] == name and row["group_type"] == kind
            ]
            selected.sort(key=lambda row: row["mean_macro_f1_drop"])
            ax.barh(
                [row["group"].replace("_", " ") for row in selected],
                [row["mean_macro_f1_drop"] for row in selected],
                xerr=[row["std_macro_f1_drop"] for row in selected],
                color="#287c8e",
                capsize=2,
            )
            ax.axvline(0, color="gray", linewidth=0.8)
            ax.set_title(name)
            ax.set_xlabel("Drop in validation macro F1")
            ax.grid(axis="x", alpha=0.15)
        fig.suptitle(
            f"{kind.title()} groups: 9 validation snippets, {args.repeats} permutations"
        )
        fig.tight_layout()
        fig.savefig(args.output / f"{kind}_importance.png", dpi=160)
        plt.close(fig)
    print(json.dumps(comparison, indent=2), flush=True)
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
