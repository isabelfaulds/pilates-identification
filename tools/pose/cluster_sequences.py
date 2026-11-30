"""Exploratory whole-video sequence clustering, using central exercise footage."""

import argparse, csv, json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from cluster_windows import frame_descriptors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    from dtaidistance import dtw_ndim
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    from sklearn.manifold import MDS
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [
        "left_elbow_angle",
        "right_elbow_angle",
        "left_knee_angle",
        "right_knee_angle",
        "left_hip_angle",
        "right_hip_angle",
        "torso_inclination",
        "body_inclination",
    ]
    paths = sorted(
        x
        for x in args.library.glob("*/summary.json")
        if (x.parent / "sequence.npz").is_file()
    )
    records = []
    sequences = []
    excluded = []
    for path in paths:
        summary = json.loads(path.read_text())
        with np.load(path.parent / "sequence.npz", allow_pickle=False) as data:
            t = data["timestamp_s"]
            start = float(t[-1] * 0.2)
            end = float(t[-1] * 0.8)
            desc = frame_descriptors(
                data["image_landmarks"],
                data["world_landmarks"],
                data["landmark_valid"],
                data["landmark_names"].tolist(),
                summary["video"]["width"],
                summary["video"]["height"],
            )
            inside = (t >= start) & (t <= end)
            matrix = np.stack([desc[n][inside] for n in names], axis=1)
            coverage = np.isfinite(matrix).mean(axis=0)
            if len(matrix) < 10 or coverage.mean() < 0.7 or coverage.min() < 0.2:
                excluded.append(
                    {
                        "video_id": summary["video_id"],
                        "name": summary["exercise_name"],
                        "coverage": coverage.tolist(),
                    }
                )
                continue
            # Uniform samples retain temporal order. Raw frame-level outputs remain unchanged.
            target = np.linspace(start, end, min(300, max(10, int((end - start) * 5))))
            seq = []
            for col in range(len(names)):
                good = np.isfinite(matrix[:, col])
                seq.append(np.interp(target, t[inside][good], matrix[good, col]))
            sequences.append(
                np.ascontiguousarray(np.stack(seq, axis=1) / 180, dtype=np.double)
            )
            records.append(
                {
                    "video_id": summary["video_id"],
                    "exercise_name": summary["exercise_name"],
                    "start_s": start,
                    "end_s": end,
                    "samples": len(target),
                    "observed_fraction": float(coverage.mean()),
                }
            )
    print("Eligible:", len(records), "excluded:", len(excluded), flush=True)
    (args.output / "snapshot.json").write_text(
        json.dumps(
            {"features": names, "records": records, "excluded": excluded}, indent=2
        )
    )
    if len(records) < 12:
        raise ValueError("Too few quality-controlled sequences")
    distances = dtw_ndim.distance_matrix_fast(
        sequences, parallel=False, window=60, compact=False
    )
    # Normalize cumulative squared error by total sequence length to reduce duration bias.
    lengths = np.array([len(x) for x in sequences])
    distances /= np.sqrt(lengths[:, None] + lengths[None, :])
    np.fill_diagonal(distances, 0)
    if not np.isfinite(distances).all():
        raise ValueError("Nonfinite sequence distances")
    np.save(args.output / "distances.npy", distances)
    scores = []
    models = {}
    for k in range(2, 11):
        labels = AgglomerativeClustering(
            n_clusters=k, metric="precomputed", linkage="average"
        ).fit_predict(distances)
        score = float(silhouette_score(distances, labels, metric="precomputed"))
        scores.append({"clusters": k, "silhouette": score})
        models[k] = labels
        print("k", k, "silhouette", score, flush=True)
    best = max(scores, key=lambda r: r["silhouette"])["clusters"]
    # Classical MDS gives a deterministic display of pairwise sequence distances.
    n = len(records)
    h = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * h @ (distances**2) @ h
    vals, vecs = np.linalg.eigh(b)
    order = np.argsort(vals)[::-1][:2]
    xy = vecs[:, order] * np.sqrt(np.maximum(vals[order], 0))
    for i, r in enumerate(records):
        r.update({f"cluster_k{k}": int(labels[i]) for k, labels in models.items()})
        r.update(x=float(xy[i, 0]), y=float(xy[i, 1]))
    with (args.output / "video_clusters.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    fig, axes = plt.subplots(3, 3, figsize=(15, 13), constrained_layout=True)
    for ax, (k, labels) in zip(axes.flat, models.items()):
        ax.scatter(xy[:, 0], xy[:, 1], c=labels, cmap="tab10", s=15, alpha=0.8)
        ax.set_title(
            f'{k} clusters; silhouette {next(s["silhouette"] for s in scores if s["clusters"]==k):.3f}'
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f"Central 60% sequences: {len(records)} videos | DTW distances | one point per video"
    )
    fig.savefig(args.output / "clusters.png", dpi=150)
    plt.close(fig)
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "snapshot_videos": len(paths),
        "included": len(records),
        "excluded": len(excluded),
        "best_silhouette_k": best,
        "scores": scores,
        "features": names,
        "method": "Central 60%; ordered joint and inclination angles; up to 5 Hz / 300 samples; linear interpolation of missing values; multidimensional DTW; length-normalized distances; average-linkage clustering. Names are metadata only.",
        "limitations": [
            "Central trim is provisional, not manually annotated.",
            "Interpolation can hide missing tracking and camera viewpoint affects inclination.",
            "Whole-video DTW remains sensitive to repetition counts and starting phase.",
            "Silhouette measures separation, not exercise-label accuracy.",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2))
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
