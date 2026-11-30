"""Refresh category_counts.csv from the exercise catalog's semicolon-separated labels."""

import argparse
from collections import Counter
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def category_counts(rows):
    counts = Counter()
    for row in rows:
        groups = {group.strip() for group in row["group"].split(";") if group.strip()}
        counts.update(groups or {"uncategorized"})
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog", type=Path, default=ROOT / "output/lagree/micro-exercises.csv"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "output/lagree/category_counts.csv"
    )
    args = parser.parse_args()
    with args.catalog.open(newline="") as source:
        counts = category_counts(csv.DictReader(source))
    selections = {}
    if args.output.exists():
        with args.output.open(newline="") as previous:
            for row in csv.DictReader(previous):
                value = row.get("use_in_training", "0") or "0"
                if value not in {"0", "1"}:
                    raise ValueError(
                        f"Invalid use_in_training for {row['category']}: {value}"
                    )
                selections[row["category"]] = value
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(["category", "video_count", "use_in_training"])
        writer.writerows(
            (category, count, selections.get(category, "0"))
            for category, count in counts
        )
    temporary.replace(args.output)
    print(f"Refreshed {args.output}")


if __name__ == "__main__":
    main()
