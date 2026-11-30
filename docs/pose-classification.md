# Two-second LSTM classification pilot

This experiment classifies a two-second landmark snippet into one of six exercise
classes. It is a **same-recording pilot**, not a test of unseen people, cameras,
or independent recordings.

## Run

```sh
.venv/bin/python -m pip install -r requirements-training.txt
.venv/bin/python tools/pose/train_lstm.py --output data/processed/experiments/my_run
```

Use a fresh output directory to preserve earlier experiments. Input defaults to
`data/processed/landmarks.csv`. No new video downloads or MediaPipe extraction
are needed. The first run is retained in `lstm_pilot`; the revised split with a
minimum training-coverage check is saved in `lstm_pilot_v2`.

## Labels

`config/pose_classes.json` defines class indices and exercise-title mappings:

0. Bear (includes Reverse bear)
1. Elevator lunge
2. Plank to pike (includes version 2 and Reverse plank to pike)
3. Spider kick
4. Standing inner thigh
5. Standing outer thigh

Labels are integers and the loss is `sparse_categorical_crossentropy`; one-hot
encoding is not needed. Video IDs and titles are used only for grouping and
labeling, never as predictive features.

## Snippets and splitting

- Sample 60 ordered frames at 30 FPS for each two-second snippet. The pilot
  requires enough source frames to sample without repeating frames.
- Candidate start times are 0.5 seconds apart. Skip snippets with fewer than 50%
  valid raw angle values; do not fill these with fabricated poses.
- Provisionally trim the first 10 and last 5 seconds of each recording. These
  intervals are based on source titles and edge trimming, not verified frame
  annotations. Setup, transitions and camera cuts still need review.
- For each source video, reserve two random test chunks and one validation chunk
  using seed 42. These are chosen before fitting the model.
- Exclude training windows intersecting any held-out chunk or its 1.5-second
  buffer. Held-out chunks also have a separating guard interval. Assert that no
  source frames are shared across splits.
- Require at least `max(2, min(10, candidate_count // 3))` training windows per
  video; redraw chunk positions if coverage is insufficient. This rule uses
  available sample counts, not model accuracy.
- Training windows can overlap each other. They are not independent recordings.

The initial split left only two Spider kick training windows. The revised split
uses the coverage rule above and keeps nine; no model architecture was selected
using test performance. Both run folders are retained for transparency.

## Features and model

Recalculate angles and temporal features inside each snippet, resetting history
at its start. This prevents pre-snippet context leaking into an example. The first
frames therefore have missing lag/mean values until sufficient history exists.

Each frame contains 54 numeric values (angles, lagged angles, averages, lagged
averages, and signed angle rates) plus 54 validity indicators. Training-only means
and standard deviations scale numeric values. Missing values become the training
mean (zero after scaling), and validity indicators distinguish them from observed
zeros. Entirely missing training features use a mean of zero and scale of one.

The input is `(batch, 60, 108)`. A 32-unit LSTM feeds a six-class softmax output.
Adam minimizes sparse categorical cross-entropy. Training uses inverse-frequency
class weights, batch size 16, up to 100 epochs, and validation-loss early stopping
with patience 12 and restoration of the best weights. The validation set contains
only nine snippets, so model selection is itself uncertain.

No training augmentation is used in this initial experiment.

## Clean and noisy tests

Both tests use the exact same 18 held-out source chunks. The noisy condition adds
independent Gaussian noise with standard deviation 0.005 to finite world XYZ
coordinates, then recalculates angles and temporal features. MediaPipe reports
world coordinates in estimated meters, so this is a nominal 5 mm landmark-noise
experiment, not a calibrated real-world camera-noise model.

Confidence scores are retained. This tests sensitivity to coordinate jitter; it
does not simulate new subjects, camera angles, detection loss, or camera cuts.
Noise is not created from training chunks and presented as independent test data.

## Outputs

Each run saves:

- `model.keras`: trained model and class-probability output.
- `preprocessing.json`: feature order, training-only scaling, class order, seed,
  temporal settings and experiment configuration.
- `split_manifest.json`: chunk times, source frame indices and split membership.
- `metrics.json`: accuracy, macro F1, per-class metrics and confusion matrices for
  clean/noisy conditions, plus a training-majority-class baseline.
- `clean_test_predictions.csv`, `noisy_test_predictions.csv`: paired per-chunk
  labels, predictions and probabilities.
- `history.json`: training/validation learning curves.

The revised run has 455 overlapping training snippets, nine validation snippets,
and 18 test snippets. Its clean and noisy conditions both classified 17/18 chunks
correctly (94.4% accuracy; macro F1 0.926). This is a small pilot result under one
split and one noise level, not an estimate of performance on new recordings. The
same accuracy does not imply identical probability outputs or universal robustness.

## Predict a snippet using the saved model

```sh
.venv/bin/python tools/pose/predict_lstm.py \
  --input data/processed/landmarks.csv \
  --experiment data/processed/experiments/lstm_pilot_v2 \
  --video-id 4hDFKBRn --start 26.5
```

The input is an extracted landmark CSV, not an RGB video. New videos first go
through pose extraction and CSV combination. The command does not require a
known exercise label for the new video; it returns the predicted class and all
six probabilities. This initial model has no trained unknown class or calibrated
confidence threshold.

## Feature-importance diagnostics

```sh
.venv/bin/python tools/pose/feature_importance.py
```

This loads the saved LSTM and its original split manifest, rebuilds inputs using
the saved training-only preprocessing, and scores permutation importance on the
nine **validation** chunks. It also fits a random forest on training-window
summaries as a second model. It does not alter or refit the LSTM.

For each numeric feature, its trajectory and validity indicator are permuted
together across clips, preserving within-clip time order. All statistics for a
forest feature move together. Scores cover individual features, six joint groups,
and five feature families, using 20 repeated permutations. A larger mean drop in
macro F1 indicates greater model reliance; groups overlap across different
grouping schemes, so their scores are not additive.

The forest uses 300 trees, minimum leaf size 3 and balanced class weights. Inputs
are each feature's window mean, standard deviation, minimum, maximum and valid
fraction, with training-only median imputation. Its built-in impurity scores are
also exported, but these are training-based and can favor continuous variables.

Outputs go under `data/processed/experiments/lstm_pilot_v2/feature_importance/`:
`permutation_importance.csv`, `forest_impurity_importance.csv`, `summary.json`,
`joint_importance.png`, and `family_importance.png`. Use a fresh `--output` folder
when rerunning. The input landmark checksum must match the saved experiment.

This is exploratory analysis: only nine validation chunks are available, features
are correlated, and permutations can violate physical consistency. Scores measure
reliance, not causal effects or the benefit of adding a feature. To select feature
sets, retrain controlled ablations using validation results; do not repeatedly
select features using final test scores. Built-in tree and permutation methods
have different limitations; see [scikit-learn's guidance](https://scikit-learn.org/stable/modules/permutation_importance.html).


## Group classification and exploration

Install analysis dependencies with `.venv/bin/python -m pip install -r requirements-analysis.txt`.

The current group baseline consumes nonoverlapping four-second snippets from the central 60% of each recording. It summarizes all native-rate extracted frames using 80 angle features, then trains a Random Forest with a whole-video holdout. This does not preserve within-snippet order. A separate four-second CNN–LSTM experiment uses 120 temporal samples and landmark coordinates, following the sequence structure described by Zhao et al. See the sequence experiment below. Native extraction remains at each source video's frame rate.

```sh
.venv/bin/python tools/pose/train_group_baseline.py --library data/processed/library/20261127T194602Z/landmarks --output data/processed/experiments/group_rf_baseline
.venv/bin/python tools/pose/cluster_video_profiles.py --library data/processed/library/20261127T194602Z/landmarks --exclude-group bear --exclude-group lunge --output data/processed/experiments/video_profiles
.venv/bin/python tools/pose/plot_video_clusters.py --input data/processed/experiments/video_profiles/video_clusters.csv --output data/processed/experiments/video_profiles/tsne_plotly.html
```

`plot_video_clusters.py` only renders saved coordinates and labels; it does not refit clustering or t-SNE. Video profiles use six angle-bin ratios, three percentiles, and standard deviation for each of eight angle measurements. The snapshot and exclusion files record which videos contribute. Dataset names, IDs, and group labels are metadata rather than clustering inputs. Generated datasets, trained models, and HTML outputs remain local. The baseline metrics, source/split manifest, and held-out video predictions are retained in `reports/group_rf_baseline/` for review.

The library processor reads a fixed `input_manifest.json` of source paths and byte sizes under its `--output` directory. It checks existing extraction hashes/settings before skipping, writes progress to `status.json`, then combines landmarks and derives temporal features. Existing output directories with incompatible metadata require explicit handling rather than silent reuse.


## Four-second group CNN–LSTM

`tools/pose/train_group_cnn_lstm.py` reads the baseline clip/source manifest so the original whole-video test assignment stays fixed. A stratified 20% of the original training videos is reserved for validation. It uses the same three groups: bear, lunge, and quadruped kick.

Each four-second clip is resampled to 120 time steps at 30 Hz from the saved native-frame landmarks. Input shape is `(120, 33, 3)`, using MediaPipe world XYZ. Coordinates are centered at the hip midpoint and divided by shoulder-to-hip distance while retaining body orientation. Low-confidence landmarks are missing; interpolation only bridges gaps of at most 0.15 seconds within the clip. Remaining values use training-only median imputation, followed by training-only standardization. Clips with less than 60% observed body-coordinate coverage are excluded. This normalization/masking and the smaller architecture differ from the paper, so this is an inspired pilot rather than a reproduction.

TimeDistributed Conv1D layers learn features over the landmark axis per frame; an LSTM reads the ordered frame features and produces class probabilities. Training uses per-video/per-class weighting, validation-loss early stopping, a maximum of 40 epochs, and a fixed seed. The test set is evaluated after training. There is no unknown class, and title labels, camera cuts and the central-60% trim remain limitations.

```sh
.venv/bin/python tools/pose/train_group_cnn_lstm.py --library data/processed/library/20261127T194602Z/landmarks --baseline data/processed/experiments/group_rf_baseline --output data/processed/experiments/group_cnn_lstm
```

Outputs include the Keras model, preprocessing parameters, clip split/coverage manifest, history, held-out clip/video predictions and metrics. Generated files remain under the ignored experiment directory. Validation is withheld from the forest's original training pool, and confidence exclusions can change the usable clips, so model scores are not a strictly identical-data comparison.


## Selected-category sequence runs

The category-level `output/lagree/category_counts.csv` now owns the `use_in_training` selection. Refresh it with `tools/lagree/category_counts.py`; selections persist by category name. The exercise catalog's `ignore=1` excludes a recording from new training datasets. Multi-label overlaps among selected categories are also excluded.

```sh
.venv/bin/python tools/lagree/category_counts.py
.venv/bin/python tools/pose/prepare_group_sequences.py --library data/processed/library/20261127T194602Z/landmarks --output data/processed/experiments/selected_groups_inputs
.venv/bin/python tools/pose/train_group_cnn_lstm.py --library data/processed/library/20261127T194602Z/landmarks --baseline data/processed/experiments/selected_groups_inputs --output data/processed/experiments/selected_groups_model
.venv/bin/python tools/pose/summarize_sequence_run.py data/processed/experiments/selected_groups_model
```

Preparation freezes the catalog and source selection, requires strictly more than ten processed non-ignored recordings per selected category, and caps bear at twenty explicitly listed basic/press/pulse/extended variants. Coordinate coverage can reduce usable counts afterward. This is name-based selection, not visual verification. Full videos are extracted; snippet preparation uses whole recordings under 30 seconds and the central 60% otherwise. The saved clip and video manifests make training independent of later catalog edits. `--baseline` names the input-manifest directory; it need not contain a trained Random Forest.

The five-class rerun artifacts in `reports/selected_groups_cnn_lstm_v2/` document 20/21 held-out videos correct, including 3/4 quadruped kicks. The completed eight-class run is documented separately in `reports/selected_groups_cnn_lstm_v3/` (53/60 held-out videos correct, 88.3%, macro F1 0.860). Its changed class set and split prevent a direct accuracy comparison with the five-class run.
