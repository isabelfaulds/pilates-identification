"""Freeze selected group videos and four-second clips for sequence training."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .train_group_cnn_lstm import sample_clip
    from .train_group_baseline import split_videos
else:
    from train_group_cnn_lstm import sample_clip
    from train_group_baseline import split_videos

BASIC_BEARS = [
    "Bear",
    "Bear 2",
    "Bear heavy",
    "Bear press",
    "Bear press heavy",
    "Bear pulse",
    "Bear pulse heavy",
    "Bear pulse and push",
    "Bear push extended",
    "Extended bear",
    "Extended bear press",
    "Reverse bear",
    "Reverse bear 2",
    "Reverse bear heavy",
    "Reverse bear press",
    "Reverse bear press heavy",
    "Reverse bear pulse",
    "Reverse bear pulse heavy",
    "Giant bear",
    "Giant bear 2",
]


def eligible_group(row, selected):
    if row.get("ignore", "0") == "1":
        return None
    labels = {g.strip() for g in row["group"].split(";")} & selected
    return next(iter(labels)) if len(labels) == 1 else None


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--catalog", type=Path, default=Path("output/lagree/micro-exercises.csv")
    )
    parser.add_argument(
        "--categories", type=Path, default=Path("output/lagree/category_counts.csv")
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    selected = {
        r["category"]
        for r in csv.DictReader(args.categories.open())
        if r["use_in_training"] == "1"
    }
    catalog = {r["id"]: r for r in csv.DictReader(args.catalog.open())}
    snapshot = []
    for p in sorted(args.library.glob("*/summary.json")):
        if not (p.parent / "sequence.npz").is_file():
            continue
        summary = json.loads(p.read_text())
        group = eligible_group(
            catalog.get(summary["video_id"], {"group": ""}), selected
        )
        if group:
            snapshot.append((p, summary, group))
    counts = Counter(group for p, s, group in snapshot)
    included = {g for g, count in counts.items() if count > 10}
    chosen = [
        (p, s, g)
        for p, s, g in snapshot
        if g in included and (g != "bear" or s["exercise_name"] in BASIC_BEARS)
    ]
    chosen.sort(
        key=lambda item: (
            item[2],
            (
                BASIC_BEARS.index(item[1]["exercise_name"])
                if item[2] == "bear"
                else item[1]["exercise_name"]
            ),
        )
    )
    videos = []
    clips = []
    excluded = []
    for path, s, group in chosen:
        with np.load(path.parent / "sequence.npz", allow_pickle=False) as d:
            points = d["world_landmarks"][:, :, :3].copy()
            good = (
                d["landmark_valid"]
                & np.isfinite(points).all(axis=-1)
                & (d["world_landmarks"][:, :, 3:5] >= 0.5).all(axis=-1)
            )
            points[~good] = np.nan
            hip = (points[:, 23] + points[:, 24]) / 2
            shoulder = (points[:, 11] + points[:, 12]) / 2
            scale = np.linalg.norm(shoulder - hip, axis=1)
            scale[scale < 1e-5] = np.nan
            points = (points - hip[:, None]) / scale[:, None, None]
            t = d["timestamp_s"]
            duration = float(t[-1] + np.median(np.diff(t)))
            # Short recordings remain whole; long recordings use central 60%.
            start, stop = (
                (0.0, duration) if duration < 30 else (0.2 * duration, 0.8 * duration)
            )
            candidates = []
            for a in np.arange(start, stop - 4 + 1e-9, 4):
                coverage = float(np.isfinite(sample_clip(t, points, a)[:, 11:]).mean())
                if coverage >= 0.6:
                    candidates.append(
                        {
                            "video_id": s["video_id"],
                            "exercise_name": s["exercise_name"],
                            "group": group,
                            "start_s": float(a),
                            "end_s": float(a + 4),
                            "observed_body_fraction": coverage,
                        }
                    )
            if len(candidates) > 20:
                candidates = [
                    candidates[i]
                    for i in np.linspace(0, len(candidates) - 1, 20, dtype=int)
                ]
            if not candidates:
                excluded.append(
                    {
                        "video_id": s["video_id"],
                        "name": s["exercise_name"],
                        "group": group,
                        "reason": "No clip with >=60% observed body coordinates",
                    }
                )
                continue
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
    splits = split_videos(videos)
    for v in videos:
        v["split"] = splits.get(v["video_id"], "insufficient_valid_videos")
    clips = [c for c in clips if c["video_id"] in splits]
    for c in clips:
        c["split"] = splits[c["video_id"]]
    write_csv(args.output / "video_manifest.csv", videos)
    write_csv(args.output / "clip_features.csv", clips)
    selection = {
        "processed_counts": dict(counts),
        "eligible_categories": sorted(included),
        "usable_video_counts": dict(
            Counter(v["group"] for v in videos if v["split"] in ["train", "test"])
        ),
        "bear_preference_names": BASIC_BEARS,
        "bear_selection": "Explicit name-based selection, not visual review. No kicks, twists, pikes or combination names.",
        "excluded": excluded,
        "trim": "Whole video if <30 s, otherwise central 60%; full native extraction unchanged.",
        "clips": len(clips),
    }
    (args.output / "selection.json").write_text(json.dumps(selection, indent=2))
    (args.output / "catalog_snapshot.json").write_text(
        json.dumps(list(catalog.values()), indent=2)
    )
    print(json.dumps(selection, indent=2), flush=True)


if __name__ == "__main__":
    main()
