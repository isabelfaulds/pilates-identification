"""Four-second landmark CNN–LSTM pilot with fixed whole-video holdouts."""

import argparse, csv, json, os, math
from pathlib import Path
from collections import Counter

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import numpy as np


def sample_clip(times, points, start):
    """Interpolate within a clip only, across confident gaps of at most .15 s."""
    grid = start + np.arange(120) / 30
    inside = (times >= start - 1e-9) & (times < start + 4 - 1e-9)
    t = times[inside]
    p = points[inside]
    result = np.full((120, 33, 3), np.nan)
    for joint in range(33):
        good = np.isfinite(p[:, joint]).all(axis=1)
        if good.sum() < 2:
            continue
        source = t[good]
        v = p[good, joint]
        right = np.searchsorted(source, grid, side="left")
        left = np.maximum(right - 1, 0)
        right = np.minimum(right, len(source) - 1)
        valid = (
            (grid >= source[0])
            & (grid <= source[-1])
            & ((source[right] - source[left]) <= 0.15 + 1e-9)
        )
        for axis in range(3):
            result[valid, joint, axis] = np.interp(grid[valid], source, v[:, axis])
    return result


def validation_ids(videos, seed=43):
    rng = np.random.default_rng(seed)
    result = set()
    for group in sorted({v["group"] for v in videos if v["split"] == "train"}):
        ids = sorted(
            v["video_id"]
            for v in videos
            if v["split"] == "train" and v["group"] == group
        )
        rng.shuffle(ids)
        result.update(ids[: max(1, math.ceil(0.2 * len(ids)))])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=40)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    videos = list(csv.DictReader((args.baseline / "video_manifest.csv").open()))
    videos = [v for v in videos if v["split"] in ["train", "test"]]
    val = validation_ids(videos)
    clips = list(csv.DictReader((args.baseline / "clip_features.csv").open()))
    classes = sorted({r["group"] for r in clips})
    sources = {}
    for path in args.library.glob("*/summary.json"):
        s = json.loads(path.read_text())
        sources[s["video_id"]] = (path, s)
    byvideo = {}
    manifest = []
    arrays = []
    labels = []
    skipped = []
    for r in clips:
        byvideo.setdefault(r["video_id"], []).append(r)
    expected = {v["video_id"]: v for v in videos}
    for identity, records in sorted(byvideo.items()):
        path, s = sources[identity]
        if s["source_sha256"] != expected[identity]["source_sha256"]:
            raise ValueError("Source changed: " + identity)
        with np.load(path.parent / "sequence.npz", allow_pickle=False) as d:
            points = d["world_landmarks"][:, :, :3].copy()
            scores = d["world_landmarks"][:, :, 3:5]
            valid = (
                d["landmark_valid"]
                & np.isfinite(points).all(axis=-1)
                & (scores >= 0.5).all(axis=-1)
            )
            points[~valid] = np.nan
            # Center at hip midpoint and scale by shoulder/hip distance, preserving orientation.
            hip = (points[:, 23] + points[:, 24]) / 2
            shoulder = (points[:, 11] + points[:, 12]) / 2
            scale = np.linalg.norm(shoulder - hip, axis=1)
            scale[scale < 1e-5] = np.nan
            normalized = (points - hip[:, None, :]) / scale[:, None, None]
            for r in records:
                a = sample_clip(d["timestamp_s"], normalized, float(r["start_s"]))
                if np.isfinite(a[:, 11:]).mean() < 0.6:
                    skipped.append(
                        {
                            **{k: r[k] for k in ["video_id", "start_s", "group"]},
                            "reason": "Confident body coordinate coverage <60%",
                        }
                    )
                    continue
                split = "validation" if identity in val else r["split"]
                arrays.append(a)
                labels.append(classes.index(r["group"]))
                manifest.append(
                    {
                        **{
                            k: r[k]
                            for k in [
                                "video_id",
                                "exercise_name",
                                "group",
                                "start_s",
                                "end_s",
                            ]
                        },
                        "split": split,
                        "observed_fraction": float(np.isfinite(a).mean()),
                    }
                )
    x = np.array(arrays, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    indices = {
        s: np.array([i for i, r in enumerate(manifest) if r["split"] == s])
        for s in ["train", "validation", "test"]
    }
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        assert not (
            {manifest[i]["video_id"] for i in indices[a]}
            & {manifest[i]["video_id"] for i in indices[b]}
        )
    for split, ix in indices.items():
        if set(y[ix]) != set(range(len(classes))):
            raise ValueError("A class has no usable clips in " + split)
    # Fit imputation and standardization on training clips only.
    flat = x[indices["train"]].reshape(-1, 99)
    median = np.array(
        [np.nanmedian(c) if np.isfinite(c).any() else 0 for c in flat.T]
    ).reshape(33, 3)
    filled = np.where(np.isfinite(x), x, median)
    mean = filled[indices["train"]].mean(axis=(0, 1))
    std = filled[indices["train"]].std(axis=(0, 1))
    std = np.where(std > 1e-6, std, 1)
    x = ((filled - mean) / std).astype(np.float32)
    (args.output / "preprocessing.json").write_text(
        json.dumps(
            {
                "classes": classes,
                "median": median.tolist(),
                "mean": mean.tolist(),
                "std": std.tolist(),
                "input_shape": [120, 33, 3],
                "fps": 30,
                "seconds": 4,
                "coordinates": "world XYZ, hip centered, torso length normalized",
                "missing": "confidence masked; interpolate <=.15 s inside clip; training-only median imputation",
            },
            indent=2,
        )
    )

    def csvout(name, rows):
        with (args.output / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    csvout("split_manifest.csv", manifest)
    (args.output / "skipped.json").write_text(json.dumps(skipped, indent=2))
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)
    from tensorflow.keras import layers as L

    model = tf.keras.Sequential(
        [
            L.Input((120, 33, 3)),
            L.TimeDistributed(L.Conv1D(32, 3, activation="relu")),
            L.TimeDistributed(L.Conv1D(64, 3, activation="relu")),
            L.TimeDistributed(L.MaxPooling1D(2)),
            L.TimeDistributed(L.Flatten()),
            L.TimeDistributed(L.Dense(32, activation="relu")),
            L.LSTM(32),
            L.Dropout(0.3),
            L.Dense(len(classes), activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    counts = Counter(manifest[i]["video_id"] for i in indices["train"])
    class_videos = Counter(expected[identity]["group"] for identity in counts)
    weights = np.array(
        [
            1 / (counts[manifest[i]["video_id"]] * class_videos[manifest[i]["group"]])
            for i in indices["train"]
        ],
        np.float32,
    )
    weights *= len(weights) / weights.sum()
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    train = (
        tf.data.Dataset.from_tensor_slices(
            (x[indices["train"]], y[indices["train"]], weights)
        )
        .shuffle(len(indices["train"]), seed=42)
        .batch(16)
        .with_options(options)
    )
    validation = (
        tf.data.Dataset.from_tensor_slices(
            (x[indices["validation"]], y[indices["validation"]])
        )
        .batch(16)
        .with_options(options)
    )
    print(
        "Split clips:",
        {k: len(v) for k, v in indices.items()},
        "classes",
        classes,
        flush=True,
    )
    history = model.fit(
        train,
        validation_data=validation,
        epochs=args.epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=7, restore_best_weights=True
            )
        ],
        verbose=2,
    )
    model.save(args.output / "model.keras")
    (args.output / "history.json").write_text(json.dumps(history.history, indent=2))
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        classification_report,
        confusion_matrix,
    )

    probabilities = model.predict(
        tf.data.Dataset.from_tensor_slices(x[indices["test"]])
        .batch(16)
        .with_options(options),
        verbose=0,
    )
    test = [manifest[i] for i in indices["test"]]
    truth = y[indices["test"]]
    pred = probabilities.argmax(axis=1)
    csvout(
        "test_clip_predictions.csv",
        [{**r, "predicted_group": classes[int(g)]} for r, g in zip(test, pred)],
    )
    video_predictions = []
    for identity in sorted({r["video_id"] for r in test}):
        ix = [i for i, r in enumerate(test) if r["video_id"] == identity]
        r = test[ix[0]]
        guess = int(probabilities[ix].mean(axis=0).argmax())
        video_predictions.append(
            {
                "video_id": identity,
                "exercise_name": r["exercise_name"],
                "group": r["group"],
                "predicted_group": classes[guess],
                "clips": len(ix),
            }
        )
    csvout("test_video_predictions.csv", video_predictions)
    vt = [r["group"] for r in video_predictions]
    vp = [r["predicted_group"] for r in video_predictions]
    result = {
        "classes": classes,
        "split_clips": {k: len(v) for k, v in indices.items()},
        "split_videos": {
            k: len({manifest[i]["video_id"] for i in ix}) for k, ix in indices.items()
        },
        "epochs": len(history.history["loss"]),
        "clip_accuracy": float(accuracy_score(truth, pred)),
        "clip_macro_f1": float(
            f1_score(
                truth,
                pred,
                labels=range(len(classes)),
                average="macro",
                zero_division=0,
            )
        ),
        "video_accuracy": float(accuracy_score(vt, vp)),
        "video_macro_f1": float(
            f1_score(vt, vp, labels=classes, average="macro", zero_division=0)
        ),
        "video_report": classification_report(
            vt, vp, labels=classes, output_dict=True, zero_division=0
        ),
        "video_confusion_matrix": confusion_matrix(vt, vp, labels=classes).tolist(),
        "skipped_clips": len(skipped),
        "limitations": [
            "Small same-library pilot; not unseen-person evaluation.",
            "Central trim and title-derived group labels not frame verified.",
            "Inspired by Zhao, not exact reproduction: smaller model, world-coordinate normalization, confidence masking and training-only imputation.",
            "Same source holdout as forest, but coverage exclusions and validation withholding change usable data.",
            "Missing coordinates imputed without explicit model mask; camera cuts and left/right errors may matter.",
        ],
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
