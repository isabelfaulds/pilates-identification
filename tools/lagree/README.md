# Lagree video tools

Run from the project root:

```sh
npm install --prefix tools/lagree
node tools/lagree/download.cjs --list
node tools/lagree/download.cjs
```

Edit `output/lagree/micro-exercises.csv`: set `training_data` to `1` for videos
to download and `0` for the rest. The downloader reads selected names and URLs
from the CSV. It saves to `data/raw/` with lowercase filenames and whitespace
replaced by underscores: `Elevator lunge` becomes `elevator_lunge.mp4`.
An optional CSV `folder` column can override the destination relative to the
project root. Duplicate destinations cause an error rather than overwriting
another selected video.

The script logs in once, downloads sequentially, skips existing nonempty files,
and uses a `.part` file until a download finishes. Use `--force` to replace
selected files or `--list` to preview without opening the browser. Failures are
reported per exercise while the rest of the batch continues.

Requires Node.js and Google Chrome. Reads `lagree_od_username` and
`lagree_od_password` from the root `.env`. Credentials and videos are ignored by
Git; browser cookies and profiles are not saved.

## Refresh catalog

```sh
node tools/lagree/catalog.cjs
```

Writes an alphabetical Markdown list, CSV, and JSON to `output/lagree/`.
Follows the logged-in library's pagination through its final response.
Catalog refreshes preserve `training_data` selections by exercise ID; new rows
default to 0.

## Extract landmarks

See [the pose pipeline](../../docs/pose-pipeline.md). It processes all local
videos under `data/raw/`, independently of the CSV download selections, and saves
results under `data/processed/landmarks/`.

## Slow, resumable catalog batch

```sh
node tools/lagree/download.cjs --first 100 --min-delay 30 --max-delay 44 --list
node tools/lagree/download.cjs --first 100 --min-delay 30 --max-delay 44
```

Selects the first 100 catalog rows (alphabetical order), without changing the
`training_data` selections. Existing nonempty files are skipped. Duplicate
sanitized names receive a `__<video_id>` suffix. Files continue to save in
`data/raw/`; the pose extractor recognizes the suffixed filenames.

The batch waits a random integer number of seconds in the configured range
between video attempts. This reduces request frequency; it does not guarantee
that a site permits or accepts automation. HTTP 401/403/429, visible verification
challenges, and other download errors stop the batch rather than retrying.

Progress is written to `data/processed/download_batches/first_100/status.json`.
It contains the PID, current phase, next download time, and per-video outcomes.
The lock file prevents two copies of the same batch from running together. Use
SIGINT/SIGTERM to stop; rerunning the command skips completed files and resumes
remaining work. This does not download the whole library or change training
labels automatically.
