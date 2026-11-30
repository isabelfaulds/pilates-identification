"""Process a fixed snapshot of local videos into separate library feature tables."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    snapshot = json.loads((root / "input_manifest.json").read_text())
    state = {
        "pid": os.getpid(),
        "status": "extracting",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "total_videos": len(snapshot),
        "completed": 0,
        "failed": [],
        "current": None,
    }

    def save():
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        temp = root / "status.tmp"
        temp.write_text(json.dumps(state, indent=2) + "\n")
        temp.replace(root / "status.json")

    def command(argv):
        print("Running:", " ".join(map(str, argv)), flush=True)
        return subprocess.run(list(map(str, argv)), cwd=ROOT).returncode

    save()
    try:
        for item in snapshot:
            video = Path(item["path"])
            state["current"] = video.name
            save()
            if not video.is_file() or video.stat().st_size != item["bytes"]:
                state["failed"].append(
                    {"video": video.name, "reason": "Source missing or changed"}
                )
                save()
                continue
            free = shutil.disk_usage(root).free
            if free < 5 * 1024**3:
                raise RuntimeError("Stopping with less than 5 GiB free disk space")
            code = command(
                [
                    sys.executable,
                    ROOT / "tools/pose/extract.py",
                    video,
                    "--output",
                    root / "landmarks",
                ]
            )
            if code:
                state["failed"].append(
                    {"video": video.name, "reason": f"Extraction exit code {code}"}
                )
            else:
                state["completed"] += 1
            save()
        if state["completed"] == 0:
            raise RuntimeError("No successfully extracted videos")
        state.update(status="combining", current=None)
        save()
        if command(
            [
                sys.executable,
                ROOT / "tools/pose/combine.py",
                "--input",
                root / "landmarks",
                "--output",
                root / "landmarks.csv",
            ]
        ):
            raise RuntimeError("Combining failed")
        state["status"] = "deriving_features"
        save()
        if command(
            [
                sys.executable,
                ROOT / "tools/pose/features.py",
                "--input",
                root / "landmarks.csv",
                "--output",
                root / "features/frames.csv",
            ]
        ):
            raise RuntimeError("Feature generation failed")
        state["status"] = "complete_with_errors" if state["failed"] else "complete"
        save()
    except BaseException as error:
        state.update(
            status="stopped" if isinstance(error, KeyboardInterrupt) else "failed",
            error=str(error),
        )
        save()
        raise


if __name__ == "__main__":
    main()
