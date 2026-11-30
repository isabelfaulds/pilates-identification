"""One row per video: eight angle distributions, clustered before t-SNE display."""

import argparse, csv, json, html
from pathlib import Path
import numpy as np

if __package__:
    from .cluster_windows import frame_descriptors
else:
    from cluster_windows import frame_descriptors

NAMES = [
    "left_elbow_angle",
    "right_elbow_angle",
    "left_knee_angle",
    "right_knee_angle",
    "left_hip_angle",
    "right_hip_angle",
    "torso_inclination",
    "body_inclination",
]
EDGES = np.arange(0, 181, 30)
COLUMNS = [
    n + "_" + s
    for n in NAMES
    for s in [
        *[f"ratio_{a}_{b}" for a, b in zip(EDGES[:-1], EDGES[1:])],
        "p10_deg",
        "p50_deg",
        "p90_deg",
        "std_deg",
    ]
]


def distribution(values, weights):
    good = (
        np.isfinite(values)
        & np.isfinite(weights)
        & (weights > 0)
        & (values >= 0)
        & (values <= 180)
    )
    v = values[good]
    w = weights[good]
    if not len(v):
        return np.full(10, np.nan)
    ratios = np.histogram(v, bins=EDGES, weights=w)[0] / w.sum()
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    percentiles = np.interp([0.1, 0.5, 0.9], (np.cumsum(w) - w / 2) / w.sum(), v)
    mean = np.average(v, weights=w)
    std = np.sqrt(np.average((v - mean) ** 2, weights=w))
    return np.r_[ratios, percentiles, std]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--library", type=Path)
    source.add_argument("--features-input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--catalog", type=Path, default=Path("output/lagree/micro-exercises.csv")
    )
    parser.add_argument("--exclude-group", action="append", default=[])
    parser.add_argument(
        "--snapshot",
        type=Path,
        help="Restrict extraction to video IDs in a prior snapshot JSON",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.features_input:
        with args.features_input.open(newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for column in [*COLUMNS, "start_s", "end_s"]:
                r[column] = float(r[column])
        paths = list(range(len(rows)))
        quality = []
        excluded = []
        snapshot = [
            {
                "video_id": r["video_id"],
                "source_features": str(args.features_input.resolve()),
            }
            for r in rows
        ]
    else:
        paths = sorted(
            p
            for p in args.library.glob("*/summary.json")
            if (p.parent / "sequence.npz").is_file()
        )
        if args.snapshot:
            ids = {r["video_id"] for r in json.loads(args.snapshot.read_text())}
            paths = [p for p in paths if json.loads(p.read_text())["video_id"] in ids]
        rows = []
        quality = []
        excluded = []
        snapshot = []
        for p in paths:
            s = json.loads(p.read_text())
            snapshot.append(
                {
                    "video_id": s["video_id"],
                    "summary_path": str(p.resolve()),
                    "source_sha256": s["source_sha256"],
                }
            )
            with np.load(p.parent / "sequence.npz", allow_pickle=False) as d:
                t = d["timestamp_s"]
                step = float(np.median(np.diff(t)))
                end = float(t[-1] + step)
                start = 0.2 * end
                stop = 0.8 * end
                # Frame intervals clipped to the retained interval; gaps > .1 s do not count as observed time.
                intervals = np.r_[np.diff(t), step]
                weights = np.maximum(
                    0,
                    np.minimum(t + np.minimum(intervals, 0.1), stop)
                    - np.maximum(t, start),
                )
                desc = frame_descriptors(
                    d["image_landmarks"],
                    d["world_landmarks"],
                    d["landmark_valid"],
                    d["landmark_names"].tolist(),
                    s["video"]["width"],
                    s["video"]["height"],
                )
                coverage = [
                    float(weights[np.isfinite(desc[n])].sum() / max(stop - start, 1e-9))
                    for n in NAMES
                ]
                metadata = {
                    "video_id": s["video_id"],
                    "exercise_name": s["exercise_name"],
                    "source_file": s["source_file"],
                    "start_s": start,
                    "end_s": stop,
                }
                quality.append(
                    {
                        **metadata,
                        **{n + "_valid_ratio": v for n, v in zip(NAMES, coverage)},
                    }
                )
                if np.mean(coverage) < 0.6 or min(coverage) < 0.1:
                    excluded.append(
                        {
                            **metadata,
                            "reason": "Mean coverage <60% or any angle coverage <10%",
                        }
                    )
                    continue
                values = np.concatenate([distribution(desc[n], weights) for n in NAMES])
                rows.append({**metadata, **dict(zip(COLUMNS, values))})
    filtered = []
    if args.exclude_group:
        with args.catalog.open(newline="") as f:
            catalog = {r["id"]: r for r in csv.DictReader(f)}
        remove = set(args.exclude_group)
        retained = []
        for r in rows:
            if r["video_id"] not in catalog:
                raise ValueError("Video ID missing from catalog: " + r["video_id"])
            groups = {g.strip() for g in catalog[r["video_id"]]["group"].split(";")}
            if groups & remove:
                filtered.append(
                    {
                        "video_id": r["video_id"],
                        "exercise_name": r["exercise_name"],
                        "groups": sorted(groups),
                    }
                )
            else:
                retained.append(r)
        rows = retained
    if len(rows) < 3:
        raise ValueError("Need at least three videos after filtering")
    (args.output / "group_filtered.json").write_text(json.dumps(filtered, indent=2))
    write_csv(args.output / "video_features.csv", rows)
    write_csv(args.output / "coverage.csv", quality) if quality else None
    (args.output / "snapshot.json").write_text(json.dumps(snapshot, indent=2))
    (args.output / "excluded.json").write_text(json.dumps(excluded, indent=2))
    print(
        "Snapshot",
        len(paths),
        "eligible",
        len(rows),
        "excluded",
        len(excluded),
        flush=True,
    )
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, adjusted_rand_score
    from sklearn.manifold import TSNE
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = np.array([[r[c] for c in COLUMNS] for r in rows])
    scaler = StandardScaler()
    x = scaler.fit_transform(raw)
    models = {}
    scores = []
    for k in range(2, min(11, len(rows))):
        model = KMeans(n_clusters=k, n_init=30, random_state=42).fit(x)
        models[k] = model
        score = float(silhouette_score(x, model.labels_))
        scores.append({"clusters": k, "silhouette": score})
        print(k, score, flush=True)
    best = max(scores, key=lambda s: s["silhouette"])["clusters"]
    labels = models[best].labels_
    xy = TSNE(
        n_components=2,
        perplexity=min(30, (len(rows) - 1) / 3),
        random_state=42,
        init="pca",
        learning_rate="auto",
    ).fit_transform(x)
    for i, r in enumerate(rows):
        r.update(
            cluster=int(labels[i]),
            tsne_x=float(xy[i, 0]),
            tsne_y=float(xy[i, 1]),
            **{f"cluster_k{k}": int(m.labels_[i]) for k, m in models.items()},
        )
    write_csv(args.output / "video_clusters.csv", rows)
    write_csv(args.output / "candidate_scores.csv", scores)
    fig, axes = plt.subplots(3, 3, figsize=(14, 12), constrained_layout=True)
    for ax, (k, m) in zip(axes.flat, models.items()):
        ax.scatter(
            xy[:, 0],
            xy[:, 1],
            c=m.labels_,
            cmap="tab10",
            vmin=0,
            vmax=9,
            s=13,
            alpha=0.8,
        )
        ax.set_title(
            f'k={k}, silhouette={next(s["silhouette"] for s in scores if s["clusters"]==k):.3f}'
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{len(rows)} videos | 80 distribution features | t-SNE display only")
    fig.savefig(args.output / "candidates.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(
        xy[:, 0], xy[:, 1], c=labels, cmap="tab10", vmin=0, vmax=9, s=23, alpha=0.8
    )
    from matplotlib.lines import Line2D

    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                color=plt.get_cmap("tab10")(c),
                label=f"Cluster {c} ({sum(labels==c)} videos)",
            )
            for c in range(best)
        ]
    )
    ax.set_title(f"Video angle profiles: {len(rows)} videos, {best} clusters")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    fig.savefig(args.output / "tsne.png", dpi=160)
    plt.close(fig)
    clusters = []
    for cluster in range(best):
        members = np.flatnonzero(labels == cluster)
        distance = np.linalg.norm(
            x[members] - models[best].cluster_centers_[cluster], axis=1
        )
        picks = members[np.argsort(distance)[:8]]
        center = raw[members].mean(axis=0)
        clusters.append(
            {
                "cluster": cluster,
                "videos": len(members),
                "representatives": [rows[i]["exercise_name"] for i in picks],
                "mean_features": dict(zip(COLUMNS, center.tolist())),
            }
        )
    stability = [
        float(
            adjusted_rand_score(
                labels,
                KMeans(n_clusters=best, n_init=30, random_state=seed).fit_predict(x),
            )
        )
        for seed in [1, 7, 99]
    ]
    summary = {
        "snapshot_videos": len(paths),
        "included": len(rows),
        "excluded": len(excluded),
        "features": COLUMNS,
        "group_filtered": len(filtered),
        "excluded_groups": args.exclude_group,
        "selected_k": best,
        "scores": scores,
        "seed_stability_ari": stability,
        "clusters": clusters,
        "method": "Central 60%; duration-weighted six 30-degree bin ratios, p10/p50/p90, and duration-weighted standard deviation for eight angles; confidence masks; 80 standardized inputs; KMeans; t-SNE for display only. Names/IDs/coverage not inputs.",
        "limitations": [
            "No temporal ordering or combined-joint configurations.",
            "Central trim unverified; camera orientation and missingness may affect features.",
            "Ratios and percentiles overlap in information; scaling may amplify rare bins.",
            "Exploratory clusters are not verified exercise categories.",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.output / "preprocessing.json").write_text(
        json.dumps(
            {
                "columns": COLUMNS,
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
                "centers": models[best].cluster_centers_.tolist(),
            },
            indent=2,
        )
    )
    # Standalone SVG: native hover labels and links, no external scripts or dependencies.
    palette = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ]
    display = (xy - xy.min(axis=0)) / np.maximum(np.ptp(xy, axis=0), 1e-9) * [
        940,
        640,
    ] + [30, 30]
    circles = []
    for r, (a, b) in zip(rows, display):
        label = html.escape(f'Cluster {r["cluster"]}: {r["exercise_name"]}')
        circles.append(
            f'<a href="https://www.lagreeod.com/exercises/{html.escape(r["video_id"])}" target="_blank"><circle cx="{a:.2f}" cy="{b:.2f}" r="5" fill="{palette[r["cluster"]]}" opacity=".8"><title>{label}</title></circle></a>'
        )
    legend = " ".join(
        f'<span style="color:{palette[c]}">● Cluster {c} ({sum(labels==c)})</span>'
        for c in range(best)
    )
    (args.output / "explore.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Video angle profiles</title><style>body{font:16px system-ui;max-width:1100px;margin:30px auto}circle:hover{stroke:black;stroke-width:3}span{margin-right:16px}</style><h1>Video angle profiles</h1><p>One point per video. Hover for name; click to open exercise. Clustering uses 80 features; t-SNE is a display, and distances between islands are not reliable.</p><p>'
        + legend
        + '</p><svg viewBox="0 0 1000 700">'
        + "".join(circles)
        + "</svg>"
    )
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
