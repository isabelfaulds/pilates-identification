"""Run remaining catalog batches only after each predecessor completes successfully."""

import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
BATCHES = ROOT / "data/processed/download_batches"
STATE = BATCHES / "remaining_queue.json"
TARGETS = [905, 1005, 1105, 1160]


def save(**values):
    values.update(
        pid=os.getpid(),
        updated_at=datetime.now(timezone.utc).isoformat(),
        targets=TARGETS,
    )
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2) + "\n")
    tmp.replace(STATE)


def wait_complete(target):
    path = BATCHES / f"first_{target}" / "status.json"
    while True:
        state = json.loads(path.read_text())
        if state["status"] == "complete":
            # Allow the downloader to release its browser and lock before proceeding.
            if not (path.parent / "run.lock").exists():
                return
        elif state["status"] in ("failed", "stopped"):
            raise RuntimeError(f'Batch {target} is {state["status"]}; queue stopped')
        try:
            os.kill(state["pid"], 0)
        except ProcessLookupError:
            raise RuntimeError(
                f"Batch {target} exited without successful cleanup; queue stopped"
            )
        time.sleep(15)


def main():
    save(status="waiting", waiting_for=805)
    wait_complete(805)
    for target in TARGETS:
        save(status="running", current_target=target)
        folder = BATCHES / f"first_{target}"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "run.log").open("a") as log:
            result = subprocess.run(
                [
                    "node",
                    "tools/lagree/download.cjs",
                    "--first",
                    str(target),
                    "--min-delay",
                    "8",
                    "--max-delay",
                    "16",
                ],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if result.returncode:
            raise RuntimeError(
                f"Batch {target} exited with code {result.returncode}; queue stopped"
            )
        wait_complete(target)
    save(status="complete")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        save(status="failed", error=str(exc))
        raise
