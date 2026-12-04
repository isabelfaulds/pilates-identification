"""Group classifier baseline with four-second clips and whole-video holdout."""

import argparse, csv, json, math, hashlib
from pathlib import Path
from collections import Counter
import numpy as np

if __package__:
    from .cluster_windows import frame_descriptors
    from .cluster_video_profiles import distribution, NAMES, COLUMNS, write_csv
else:
    from cluster_windows import frame_descriptors
    from cluster_video_profiles import distribution, NAMES, COLUMNS, write_csv

GROUPS = [
    "bear",
    "lunge",
    "quadruped kick",
    "plank to pike",
    "saw",
    "side sweep",
    "standing thigh",
    "spider kick",
]


def resolve_group(tags):
    tags = {t.strip() for t in tags.split(";") if t.strip()}
    if "elevator lunge" in tags:
        tags.add("lunge")
    eligible = tags & set(GROUPS)
    return next(iter(eligible)) if len(eligible) == 1 else None


def split_videos(videos, seed=42):
    rng = np.random.default_rng(seed)
    splits = {}
    for group in sorted({v["group"] for v in videos}):
        ids = sorted(v["video_id"] for v in videos if v["group"] == group)
        if len(ids) < 6:
            continue
        ids = np.array(ids)
        rng.shuffle(ids)
        test = set(ids[: max(2, math.ceil(len(ids) * 0.25))])
        for identity in ids:
            splits[str(identity)] = "test" if identity in test else "train"
    return splits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--catalog", type=Path, default=Path("output/lagree/micro-exercises.csv")
    )
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    catalog = {r["id"]: r for r in csv.DictReader(args.catalog.open())}
    paths = sorted(
        x
        for x in args.library.glob("*/summary.json")
        if (x.parent / "sequence.npz").is_file()
    )
    videos = []
    clips = []
    excluded = []
    for path in paths:
        s = json.loads(path.read_text())
        row = catalog.get(s["video_id"])
        group = (
            resolve_group(row["group"])
            if row and row.get("ignore", "0") != "1"
            else None
        )
        if group is None:
            continue
        with np.load(path.parent / "sequence.npz", allow_pickle=False) as d:
            t = d["timestamp_s"]
            step = float(np.median(np.diff(t)))
            duration = float(t[-1] + step)
            desc = frame_descriptors(
                d["image_landmarks"],
                d["world_landmarks"],
                d["landmark_valid"],
                d["landmark_names"].tolist(),
                s["video"]["width"],
                s["video"]["height"],
            )
            candidates = []
            for start in np.arange(0.2 * duration, 0.8 * duration - 4 + 1e-9, 4):
                intervals = np.r_[np.diff(t), step]
                weights = np.maximum(
                    0,
                    np.minimum(t + np.minimum(intervals, 0.1), start + 4)
                    - np.maximum(t, start),
                )
                coverage = np.array(
                    [weights[np.isfinite(desc[n])].sum() / 4 for n in NAMES]
                )
                if coverage.mean() < 0.6 or coverage.min() < 0.1:
                    continue
                features = np.concatenate(
                    [distribution(desc[n], weights) for n in NAMES]
                )
                if not np.isfinite(features).all():
                    continue
                candidates.append(
                    {
                        "video_id": s["video_id"],
                        "exercise_name": s["exercise_name"],
                        "group": group,
                        "start_s": float(start),
                        "end_s": float(start + 4),
                        **dict(zip(COLUMNS, features)),
                    }
                )
            if len(candidates) > 20:
                candidates = [
                    candidates[i]
                    for i in np.linspace(0, len(candidates) - 1, 20, dtype=int)
                ]
            if candidates:
                videos.append(
                    {
                        "video_id": s["video_id"],
                        "exercise_name": s["exercise_name"],
                        "group": group,
                        "clips": len(candidates),
                        "source_sha256": s["source_sha256"],
                    }
                )
                clips.extend(candidates)
            else:
                excluded.append(
                    {
                        "video_id": s["video_id"],
                        "group": group,
                        "reason": "No four-second windows pass coverage filters",
                    }
                )
    splits = split_videos(videos)
    clips = [c for c in clips if c["video_id"] in splits]
    for c in clips:
        c["split"] = splits[c["video_id"]]
    for v in videos:
        v["split"] = splits.get(v["video_id"], "insufficient_class_videos")
    write_csv(args.output / "video_manifest.csv", videos)
    write_csv(args.output / "clip_features.csv", clips)
    (args.output / "excluded.json").write_text(json.dumps(excluded, indent=2))
    train = [r for r in clips if r["split"] == "train"]
    test = [r for r in clips if r["split"] == "test"]
    classes = sorted({r["group"] for r in train})
    if len(classes) < 2:
        raise ValueError("Not enough groups with six valid videos each")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        classification_report,
        confusion_matrix,
    )
    from sklearn.dummy import DummyClassifier
    import joblib

    x = lambda data: np.array([[r[c] for c in COLUMNS] for r in data])
    y = lambda data: np.array([r["group"] for r in data])
    counts = Counter(r["video_id"] for r in train)
    groupcounts = Counter(v["group"] for v in videos if v["split"] == "train")
    weights = np.array(
        [1 / (counts[r["video_id"]] * groupcounts[r["group"]]) for r in train]
    )
    weights *= len(weights) / weights.sum()
    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=42,
        n_jobs=2,
    )
    model.fit(x(train), y(train), sample_weight=weights)
    pred = model.predict(x(test))
    probs = model.predict_proba(x(test))
    dummy = DummyClassifier(strategy="most_frequent").fit(x(train), y(train))
    predictions = [
        {
            **{
                k: r[k]
                for k in ["video_id", "exercise_name", "group", "start_s", "end_s"]
            },
            "predicted_group": str(label),
        }
        for r, label in zip(test, pred)
    ]
    write_csv(args.output / "test_predictions.csv", predictions)
    video_predictions = []
    for identity in sorted({r["video_id"] for r in test}):
        indices = [i for i, r in enumerate(test) if r["video_id"] == identity]
        r = test[indices[0]]
        guess = str(model.classes_[np.argmax(probs[indices].mean(axis=0))])
        video_predictions.append(
            {
                "video_id": identity,
                "exercise_name": r["exercise_name"],
                "group": r["group"],
                "predicted_group": guess,
                "clips": len(indices),
            }
        )
    write_csv(args.output / "test_video_predictions.csv", video_predictions)
    truth = [v["group"] for v in video_predictions]
    guess = [v["predicted_group"] for v in video_predictions]
    result = {
        "snapshot_processed_videos": len(paths),
        "classes": classes,
        "training_videos": sum(v["split"] == "train" for v in videos),
        "test_videos": len(video_predictions),
        "training_clips": len(train),
        "test_clips": len(test),
        "counts_by_group": {
            c: {
                "train_videos": sum(
                    v["group"] == c and v["split"] == "train" for v in videos
                ),
                "test_videos": sum(
                    v["group"] == c and v["split"] == "test" for v in videos
                ),
            }
            for c in classes
        },
        "clip_accuracy": float(accuracy_score(y(test), pred)),
        "clip_macro_f1": float(f1_score(y(test), pred, average="macro")),
        "majority_clip_accuracy": float(
            accuracy_score(y(test), dummy.predict(x(test)))
        ),
        "video_accuracy": float(accuracy_score(truth, guess)),
        "video_macro_f1": float(f1_score(truth, guess, average="macro")),
        "video_report": classification_report(
            truth, guess, labels=classes, output_dict=True, zero_division=0
        ),
        "video_confusion_matrix": confusion_matrix(
            truth, guess, labels=classes
        ).tolist(),
        "features": COLUMNS,
        "method": "Random forest, four-second nonoverlapping windows in central 60%, native-frame duration-weighted angle profiles, per-video/per-class equal training weight, seed42 whole-video stratified holdout. Classes with <6 valid videos omitted. Elevator merged into lunge; ambiguous multi-group clips omitted.",
        "limitations": [
            "Video-title labels and central trimming not frame verified.",
            "Same library/instructors may occur on both sides; this does not establish new-person generalization.",
            "Only groups meeting coverage/count thresholds included; no unknown class.",
            "No temporal ordering in these 80 features; this baseline is not a reproduction of either paper.",
        ],
    }
    assert not ({r["video_id"] for r in train} & {r["video_id"] for r in test})
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2))
    joblib.dump(
        {"model": model, "columns": COLUMNS, "classes": classes},
        args.output / "model.joblib",
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ["features", "video_report"]},
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
