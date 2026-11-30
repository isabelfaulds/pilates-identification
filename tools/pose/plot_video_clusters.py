"""Plot saved video clusters with hover names, without refitting the analysis."""

import argparse, csv, html
from pathlib import Path
import plotly.graph_objects as go


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = list(csv.DictReader(args.input.open()))
    colors = [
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
    fig = go.Figure()
    for cluster in sorted({int(r["cluster"]) for r in rows}):
        selected = [r for r in rows if int(r["cluster"]) == cluster]
        fig.add_trace(
            go.Scatter(
                x=[float(r["tsne_x"]) for r in selected],
                y=[float(r["tsne_y"]) for r in selected],
                mode="markers",
                name=f"Cluster {cluster} ({len(selected)} videos)",
                marker={"size": 10, "color": colors[cluster % 10], "opacity": 0.85},
                customdata=[
                    [
                        html.escape(r["exercise_name"]),
                        cluster,
                        html.escape(r["source_file"]),
                        html.escape(r["video_id"]),
                    ]
                    for r in selected
                ],
                hovertemplate="%{customdata[0]}<br>Cluster %{customdata[1]}<extra></extra>",
            )
        )
    fig.update_layout(
        title=f"Video angle profiles — {len(rows)} videos",
        template="plotly_white",
        xaxis_title="t-SNE 1",
        yaxis_title="t-SNE 2",
        hovermode="closest",
        hoverlabel={"font_size": 15, "namelength": -1},
        height=800,
        margin={"t": 110, "b": 90},
        annotations=[
            {
                "text": "One point per video · Hover for exercise name · Click a point for its MP4 path",
                "xref": "paper",
                "yref": "paper",
                "x": 0,
                "y": 1.08,
                "showarrow": False,
                "xanchor": "left",
            },
            {
                "text": "Clusters use 72 angle-distribution features. t-SNE is for display; distances between islands are not reliable.",
                "xref": "paper",
                "yref": "paper",
                "x": 0,
                "y": -0.12,
                "showarrow": False,
                "xanchor": "left",
            },
        ],
    )
    # Text content avoids interpreting file paths or exercise names as markup.
    script = """var plot=document.getElementById('{plot_id}');var details=document.createElement('pre');details.style='white-space:pre-wrap;font:15px monospace;padding:12px';plot.after(details);plot.on('plotly_click',function(event){var d=event.points[0].customdata;var textarea=document.createElement('textarea');textarea.innerHTML=d[2];details.textContent=textarea.value;});"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(
        args.output,
        include_plotlyjs=True,
        full_html=True,
        post_script=script,
        config={"responsive": True, "displaylogo": False, "scrollZoom": True},
    )
    print(f"Saved {len(rows)} points to {args.output}")


if __name__ == "__main__":
    main()
