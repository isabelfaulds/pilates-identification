"""Exploratory movement clustering: names/IDs are metadata, never inputs."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import textwrap

import numpy as np

if __package__:
    from .features import ANGLE_JOINTS
else:
    from features import ANGLE_JOINTS

ROOT = Path(__file__).resolve().parents[2]
CORE_NAMES = list(ANGLE_JOINTS) + [
    "torso_inclination",
    "body_inclination",
    "hip_elevation",
    "ankle_separation",
]
FEATURE_NAMES = [
    name + "_" + stat for name in CORE_NAMES for stat in ("mean", "std")
] + [name + "_mean_abs_velocity" for name in ANGLE_JOINTS]


def inclination(vector):
    """Degrees from image-up: 0 upright, 90 horizontal, 180 inverted."""
    length = np.linalg.norm(vector, axis=-1)
    out = np.degrees(np.arctan2(np.abs(vector[..., 0]), -vector[..., 1]))
    return np.where(np.isfinite(vector).all(axis=-1) & (length > 1e-8), out, np.nan)


def valid_midpoint(points, valid, indices):
    weights = valid[:, indices]
    selected = points[:, indices]
    total = np.where(weights[..., None], selected, 0).sum(axis=1)
    count = weights.sum(axis=1)
    return np.where(count[:, None] > 0, total / np.maximum(count[:, None], 1), np.nan)


def frame_descriptors(image, world, landmark_valid, names, width, height):
    index = {name: i for i, name in enumerate(names)}
    valid = (
        landmark_valid
        & np.isfinite(world[:, :, :3]).all(axis=-1)
        & (world[:, :, 3] >= 0.5)
        & (world[:, :, 4] >= 0.5)
    )
    result = {}
    for name, joints in ANGLE_JOINTS.items():
        a, b, c = [index[j] for j in joints]
        u = world[:, a, :3] - world[:, b, :3]
        v = world[:, c, :3] - world[:, b, :3]
        nu = np.linalg.norm(u, axis=1)
        nv = np.linalg.norm(v, axis=1)
        cosine = np.sum(u * v, axis=1) / np.maximum(nu * nv, 1e-20)
        angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        good = valid[:, a] & valid[:, b] & valid[:, c] & (nu > 1e-8) & (nv > 1e-8)
        result[name] = np.where(good, angles, np.nan)
    pixels = image[:, :, :2] * np.array([width, height])
    groups = {
        part: [index["left_" + part], index["right_" + part]]
        for part in ("shoulder", "hip", "ankle")
    }
    mids = {part: valid_midpoint(pixels, valid, ix) for part, ix in groups.items()}
    world_mids = {
        part: valid_midpoint(world[:, :, :3], valid, ix) for part, ix in groups.items()
    }
    result["torso_inclination"] = inclination(mids["shoulder"] - mids["hip"])
    result["body_inclination"] = inclination(mids["shoulder"] - mids["ankle"])
    torso_pixels = np.linalg.norm(mids["shoulder"] - mids["hip"], axis=1)
    elevation = (
        (mids["shoulder"][:, 1] + mids["ankle"][:, 1]) / 2 - mids["hip"][:, 1]
    ) / np.maximum(torso_pixels, 1e-8)
    result["hip_elevation"] = np.where(torso_pixels > 1e-8, elevation, np.nan)
    torso_world = np.linalg.norm(world_mids["shoulder"] - world_mids["hip"], axis=1)
    a, b = groups["ankle"]
    distance = np.linalg.norm(world[:, a, :3] - world[:, b, :3], axis=1)
    result["ankle_separation"] = np.where(
        valid[:, a] & valid[:, b] & (torso_world > 1e-8),
        distance / np.maximum(torso_world, 1e-8),
        np.nan,
    )
    return result


def summarize_window(descriptors, times):
    values = []
    for name in CORE_NAMES:
        column = descriptors[name]
        good = column[np.isfinite(column)]
        values.extend(
            [float(good.mean()), float(good.std())]
            if len(good) >= len(times) * 0.5
            else [np.nan, np.nan]
        )
    dt = np.diff(times)
    for name in ANGLE_JOINTS:
        column = descriptors[name]
        valid = (
            np.isfinite(column[1:])
            & np.isfinite(column[:-1])
            & (dt > 0)
            & (dt <= 0.1 + 1e-9)
        )
        velocity = np.abs(np.diff(column)[valid] / dt[valid])
        values.append(
            float(velocity.mean()) if len(velocity) >= max(1, len(dt) * 0.5) else np.nan
        )
    return np.array(values, dtype=float)


def collect_windows(library, seconds=2.0, max_windows=20):
    folders = sorted(
        p
        for p in library.iterdir()
        if p.is_dir()
        and not p.name.startswith(".")
        and (p / "sequence.npz").is_file()
        and (p / "summary.json").is_file()
    )
    snapshot = []
    records = []
    values = []
    coverage = []
    for folder in folders:
        summary = json.loads((folder / "summary.json").read_text())
        path = folder / "sequence.npz"
        snapshot.append(
            {
                "video_id": summary["video_id"],
                "sequence_file": str(path.resolve()),
                "source_sha256": summary["source_sha256"],
                "sequence_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        with np.load(path, allow_pickle=False) as data:
            times = data["timestamp_s"]
            frames = data["frame_index"]
            descriptors = frame_descriptors(
                data["image_landmarks"],
                data["world_landmarks"],
                data["landmark_valid"],
                data["landmark_names"].tolist(),
                summary["video"]["width"],
                summary["video"]["height"],
            )
            candidates = []
            duration = times[-1] + (
                float(np.median(np.diff(times))) if len(times) > 1 else 0
            )
            for start in np.arange(10.0, duration - 5.0 - seconds + 1e-9, seconds):
                indices = np.flatnonzero(
                    (times >= start - 1e-9) & (times < start + seconds - 1e-9)
                )
                if (
                    len(indices) < 2
                    or times[indices[-1]] - times[indices[0]] < seconds - 0.2
                ):
                    continue
                if np.max(np.diff(times[indices])) > 0.1 + 1e-9:
                    continue
                selected = {
                    name: column[indices] for name, column in descriptors.items()
                }
                core = np.stack([selected[name] for name in CORE_NAMES], axis=1)
                if np.isfinite(core).mean() < 0.6:
                    continue
                features = summarize_window(selected, times[indices])
                if np.isfinite(features).mean() < 0.6:
                    continue
                center = indices[len(indices) // 2]
                record = {
                    "video_id": summary["video_id"],
                    "exercise_name": summary["exercise_name"],
                    "source_file": summary["source_file"],
                    "start_s": float(start),
                    "end_s": float(start + seconds),
                    "center_s": float(times[center]),
                    "center_source_s": float(
                        times[center] + summary["timestamp_origin_source_s"]
                    ),
                    "center_frame_index": int(frames[center]),
                }
                candidates.append((record, features))
            if len(candidates) > max_windows:
                candidates = [
                    candidates[i]
                    for i in np.linspace(0, len(candidates) - 1, max_windows, dtype=int)
                ]
            coverage.append(
                {
                    "video_id": summary["video_id"],
                    "exercise_name": summary["exercise_name"],
                    "windows": len(candidates),
                }
            )
            for record, features in candidates:
                records.append(record)
                values.append(features)
    if not values:
        raise ValueError("No windows pass quality checks")
    return records, np.stack(values), snapshot, coverage


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def example_sheet(output, cluster, members, distances, records):
    import av
    from PIL import Image, ImageOps, ImageDraw, ImageFont

    chosen = []
    seen = set()
    for i in sorted(members, key=lambda i: distances[i]):
        if records[i]["video_id"] in seen:
            continue
        chosen.append(i)
        seen.add(records[i]["video_id"])
        if len(chosen) == 6:
            break
    canvas = Image.new("RGB", (1200, 800), "#f2f2f2")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    draw.text(
        (12, 10),
        f"Cluster {cluster}: representative windows from different videos",
        fill="black",
        font=font,
    )
    failures = []
    for slot, i in enumerate(chosen):
        record = records[i]
        x = (slot % 3) * 400
        y = 45 + (slot // 3) * 375
        try:
            with av.open(record["source_file"]) as video:
                stream = video.streams.video[0]
                video.seek(
                    max(0, int(record["center_source_s"] / stream.time_base)),
                    stream=stream,
                    backward=True,
                )
                picture = None
                for frame in video.decode(video=0):
                    picture = frame.to_image()
                    if (
                        float(frame.pts * frame.time_base)
                        >= record["center_source_s"] - 1e-6
                    ):
                        break
                if picture is None:
                    raise ValueError("Frame not found")
                canvas.paste(
                    ImageOps.pad(picture.convert("RGB"), (390, 290), color="white"),
                    (x + 5, y),
                )
        except Exception as error:
            failures.append({"video_id": record["video_id"], "error": str(error)})
        caption = "\n".join(textwrap.wrap(record["exercise_name"], 38)[:3])
        caption += f"\n{record['start_s']:.0f}-{record['end_s']:.0f}s"
        draw.multiline_text(
            (x + 8, y + 296), caption, fill="black", font=font, spacing=2
        )
    canvas.save(output / f"cluster_{cluster}_examples.jpg", quality=90)
    return chosen, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library",
        type=Path,
        required=True,
        help="Folder containing per-video NPZ outputs",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--clusters", type=int, help="Override automatic silhouette selection"
    )
    parser.add_argument("--max-windows", type=int, default=20)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a fresh output folder")
    if args.max_windows < 1:
        parser.error("--max-windows must be positive")
    records, raw, snapshot, coverage = collect_windows(
        args.library, max_windows=args.max_windows
    )
    print(
        f'Collected {len(records)} windows from {sum(item["windows"]>0 for item in coverage)}/{len(coverage)} videos',
        flush=True,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, adjusted_rand_score
    from sklearn.decomposition import PCA

    keep = np.flatnonzero(np.isfinite(raw).any(axis=0))
    if len(keep) < 2:
        raise ValueError("Not enough observed descriptors")
    imputer = SimpleImputer(strategy="median")
    filled = imputer.fit_transform(raw[:, keep])
    low, high = np.quantile(filled, [0.01, 0.99], axis=0)
    clipped = np.clip(filled, low, high)
    variable = np.flatnonzero(clipped.std(axis=0) > 1e-8)
    clipped = clipped[:, variable]
    names = [FEATURE_NAMES[keep[i]] for i in variable]
    scaler = StandardScaler()
    features = scaler.fit_transform(clipped)
    models = {}
    scores = []
    for k in range(2, min(10, len(features) - 1) + 1):
        model = KMeans(n_clusters=k, n_init=20, random_state=42).fit(features)
        if len(np.unique(model.labels_)) != k:
            continue
        score = float(
            silhouette_score(
                features,
                model.labels_,
                sample_size=min(2000, len(features)),
                random_state=42,
            )
        )
        models[k] = model
        scores.append(
            {"clusters": k, "silhouette": score, "inertia": float(model.inertia_)}
        )
        print("k", k, "silhouette", round(score, 3), flush=True)
    if not models:
        raise ValueError("No usable clustering fits")
    best = max(scores, key=lambda row: row["silhouette"])["clusters"]
    chosen = args.clusters if args.clusters is not None else best
    if chosen not in models:
        raise ValueError("--clusters is outside the fitted range")
    model = models[chosen]
    labels = model.labels_
    pca = PCA(n_components=2)
    projection = pca.fit_transform(features)
    distances = np.linalg.norm(features - model.cluster_centers_[labels], axis=1)
    for i, record in enumerate(records):
        record.update(
            cluster=int(labels[i]),
            pc1=float(projection[i, 0]),
            pc2=float(projection[i, 1]),
        )
        for k, fitted in models.items():
            record[f"cluster_k{k}"] = int(fitted.labels_[i])
    write_csv(args.output / "window_clusters.csv", records)
    write_csv(args.output / "candidate_scores.csv", scores)
    write_csv(args.output / "video_coverage.csv", coverage)
    write_csv(
        args.output / "window_features.csv",
        [
            {
                "video_id": row["video_id"],
                "start_s": row["start_s"],
                **{
                    name: float(value) if np.isfinite(value) else ""
                    for name, value in zip(FEATURE_NAMES, vector)
                },
            }
            for row, vector in zip(records, raw)
        ],
    )
    video_rows = []
    for video_id in sorted({row["video_id"] for row in records}):
        ix = np.array(
            [i for i, row in enumerate(records) if row["video_id"] == video_id]
        )
        counts = np.bincount(labels[ix], minlength=chosen)
        video_rows.append(
            {
                "video_id": video_id,
                "exercise_name": records[ix[0]]["exercise_name"],
                "windows": len(ix),
                "dominant_cluster": int(counts.argmax()),
                "pc1": float(projection[ix, 0].mean()),
                "pc2": float(projection[ix, 1].mean()),
                **{
                    f"cluster_{k}_fraction": float(counts[k] / len(ix))
                    for k in range(chosen)
                },
            }
        )
    write_csv(args.output / "video_clusters.csv", video_rows)
    cluster_summaries = []
    preview_errors = []
    for cluster in range(chosen):
        members = np.flatnonzero(labels == cluster).tolist()
        examples, errors = example_sheet(
            args.output, cluster, members, distances, records
        )
        preview_errors.extend(errors)
        standardized_mean = features[members].mean(axis=0)
        discriminating = np.argsort(np.abs(standardized_mean))[::-1][:6]
        cluster_summaries.append(
            {
                "cluster": cluster,
                "windows": len(members),
                "videos": len({records[i]["video_id"] for i in members}),
                "top_names": Counter(
                    records[i]["exercise_name"] for i in members
                ).most_common(10),
                "representatives": [records[i] for i in examples],
                "top_standardized_descriptors": {
                    names[j]: float(standardized_mean[j]) for j in discriminating
                },
            }
        )
    stability = []
    for seed in [1, 7, 99]:
        other = KMeans(n_clusters=chosen, n_init=20, random_state=seed).fit_predict(
            features
        )
        stability.append(
            {
                "seed": seed,
                "adjusted_rand_vs_seed42": float(adjusted_rand_score(labels, other)),
            }
        )
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "snapshot_videos": len(snapshot),
        "videos_with_windows": len(video_rows),
        "windows": len(records),
        "window_seconds": 2,
        "stride_seconds": 2,
        "max_windows_per_video": args.max_windows,
        "trim_seconds": [10, 5],
        "input_feature_names": names,
        "selected_clusters": chosen,
        "silhouette_best_clusters": best,
        "selected_silhouette": next(
            row["silhouette"] for row in scores if row["clusters"] == chosen
        ),
        "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
        "seed_stability": stability,
        "clusters": cluster_summaries,
        "preview_errors": preview_errors,
        "method": "median imputation; per-column 1st/99th percentile clipping; standard scaling; KMeans in feature space, PCA only for plots",
        "excluded_inputs": [
            "exercise names",
            "video IDs",
            "name-derived groups",
            "confidence/missingness flags",
        ],
        "cautions": [
            "Exploratory window groups, not verified exercise classes or classification accuracy.",
            "Body inclination is relative to image vertical; camera viewpoint/tilt can influence groups.",
            "Repeated movements, imputation, residual tracking errors and correlated descriptors can influence clusters.",
            "Video overview points average window positions; they do not preserve temporal ordering.",
            "Trim intervals are provisional and not manually verified exercise annotations.",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "input_snapshot.json").write_text(
        json.dumps(snapshot, indent=2) + "\n"
    )
    (args.output / "preprocessing.json").write_text(
        json.dumps(
            {
                "kept_raw_indices": keep.tolist(),
                "variable_indices": variable.tolist(),
                "imputer_statistics": imputer.statistics_.tolist(),
                "clip_low": low.tolist(),
                "clip_high": high.tolist(),
                "scale_mean": scaler.mean_.tolist(),
                "scale_std": scaler.scale_.tolist(),
                "cluster_centers": model.cluster_centers_.tolist(),
                "pca_components": pca.components_.tolist(),
                "pca_mean": pca.mean_.tolist(),
            },
            indent=2,
        )
        + "\n"
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for cluster in range(chosen):
        ix = labels == cluster
        axes[0].scatter(
            projection[ix, 0],
            projection[ix, 1],
            s=15,
            alpha=0.5,
            color=colors(cluster),
            label=f"Cluster {cluster}",
        )
        selected = [row for row in video_rows if row["dominant_cluster"] == cluster]
        axes[1].scatter(
            [row["pc1"] for row in selected],
            [row["pc2"] for row in selected],
            s=32,
            alpha=0.8,
            color=colors(cluster),
            label=f"Cluster {cluster}",
        )
    axes[0].set_title("Each point: a two-second window")
    axes[1].set_title("Each point: a video mean of its windows")
    for ax in axes:
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} variance)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
        ax.grid(alpha=0.15)
        ax.legend(fontsize=8)
    fig.suptitle(
        f"{len(records)} windows / {len(video_rows)} videos | K-means k={chosen} | PCA display only"
    )
    fig.tight_layout()
    fig.savefig(args.output / "clusters.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(3, 3, figsize=(12, 10), sharex=True, sharey=True)
    for ax, (k, fitted) in zip(axes.flat, models.items()):
        ax.scatter(
            projection[:, 0],
            projection[:, 1],
            c=fitted.labels_,
            cmap="tab10",
            s=4,
            alpha=0.5,
            vmin=0,
            vmax=9,
        )
        score = next(row["silhouette"] for row in scores if row["clusters"] == k)
        ax.set_title(f"k={k}, silhouette={score:.3f}", fontsize=10)
    for ax in list(axes.flat)[len(models) :]:
        ax.set_visible(False)
    fig.suptitle("Alternative cluster counts on the same PCA projection")
    fig.tight_layout()
    fig.savefig(args.output / "candidate_clusters.png", dpi=140)
    plt.close(fig)
    print("Saved", args.output, "selected k", chosen, flush=True)


if __name__ == "__main__":
    main()
