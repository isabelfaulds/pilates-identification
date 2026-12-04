# Project Report

### Problem Statement

Action recognition from a short video snippet.

The goal is to identify a specific Lagree exercise from approximately two to three
seconds of new video. MediaPipe extracts body landmarks from each frame, and a
classifier uses the resulting movement sequence to predict an exercise label.
We are focusing on individual exercises first; broader categories can be
considered later.

### Common Techniques

LSTM and GRU models process ordered sequences and can learn how features change
over time. For example, a plank-to-pike sequence may contain changes in hip angle
that help distinguish it from a held plank position.

The initial pilot uses two-second examples: 60 frames at 30 frames per second.
A three-second example would contain approximately 90 frames. The model input has the shape:

```text
number of examples × frames per example × features per frame
```

During training, the model learns a mapping from labeled movement sequences to
exercise categories. During inference, it applies that learned mapping to a new
snippet. Test data evaluates this mapping; it is not used to train the model.

A simpler comparison is an SVM or MLP using summaries of each time window, such
as mean angles, angle ranges, and variability. These summaries contain less
information about movement order than an ordered sequence.

### Processing Pipeline

```text
Raw video → MediaPipe landmarks → angle and temporal features
          → labeled time windows → classifier → exercise prediction
```

- Input videos: `data/raw/`
- Combined landmarks: `data/processed/landmarks.csv`
- Landmarks with engineered features: `data/processed/features/frames.csv`

The processed training dataset contains nine video sequences and 17,785 frame rows. These
rows are correlated observations, not 17,785 independent training examples.
Landmark extraction, feature processing, and a preliminary six-class LSTM
experiment are implemented. This experiment uses held-out sections of the same
recordings; independent-recording evaluation remains future work.

### Feature Engineering


| Feature | Captures |
| --- | --- |
| Joint angles | Body configuration |
| Lagged angles | Previous configurations |
| Trailing averages | Smoothed configuration |
| Lagged averages | Previous smoothed configurations |
| Angle change per second | Speed and direction of angle change |

Each frame retains its video identity, timestamp, landmarks, and confidence
information. Video names and IDs are metadata, not classifier inputs.

Joint angles are calculated separately for the left and right sides:

| Angle | Landmarks; angle measured at the middle joint |
| --- | --- |
| Elbow | Shoulder–elbow–wrist |
| Knee | Hip–knee–ankle |
| Hip | Shoulder–hip–knee |

Angles use MediaPipe's estimated 3D world coordinates and are measured in degrees.
An unreliable angle remains missing, with a validity flag, rather than becoming
zero.

Temporal features currently include:

- Angle lags of 0.1, 0.5, and 1 second.
- Trailing angle averages over 0.5 and 1 second.
- Each trailing average lagged by 0.5 seconds.
- Signed angle change per second, calculated from consecutive valid frames and actual timestamps.

These features use current or past observations only. History resets between
videos or annotated segments, across long frame gaps, and when an angle becomes
invalid. Some features require up to 1.5 seconds of valid history to become
available. Training and inference must use the same history and warm-up rules.

#### Feature Importance

![Joint-group feature importance for LSTM and random forest](docs/examples/joint-feature-importance.png)

The chart shows the mean drop in validation macro F1 when all features for a joint
are permuted together. Larger drops indicate greater model reliance. Error bars
show variation across 20 permutations, not confidence intervals. Scores use nine
validation snippets and are exploratory.

### Possible Additional Features

Joint velocity vectors could additionally describe landmark movement in 3D.
Angle changes per second are already included in the current features. A dense vector
field across the full image is not required for the initial skeleton-based model.

Averages may reduce landmark jitter, but they can also smooth out useful motion.
We can compare angles alone, angles with lags, and angles with lags and averages
to test whether these features improve validation performance.

### Training and Evaluation Plan

1. Mark usable exercise intervals, excluding setup, explanations, and transitions.
   Video titles alone do not provide reliable frame-level labels.
2. Split by recording or instructor before creating time windows. Keep related
   recordings together where possible to reduce leakage.
3. Create fixed-duration windows within labeled intervals (two seconds in the initial pilot). Training
   windows may overlap, but they must not overlap validation or test data.
4. Fit preprocessing on training data only. Use validation data for model and
   feature choices, then evaluate the selected approach on held-out test data.
5. Compare classification accuracy, per-class F1-scores, confusion matrices, and
   end-to-end inference latency.

Several classes currently have only one source recording. A held-out section of
the same recording can support a preliminary test, with a gap and feature-history
reset at the boundary, but it does not establish performance on a new person or
camera angle. More independent recordings are needed for that evaluation.

### Initial Two-Second Classification Experiment

The pilot uses 60 ordered frames at 30 FPS, with 54 numeric features and 54
validity indicators per frame. A 32-unit LSTM predicts one of six classes with
softmax. Integer labels use sparse categorical cross-entropy. Reverse Bear and
reverse/version-2 Plank to pike are grouped with their base exercises in the
editable class map.

The revised split contains 455 overlapping training windows, nine validation
windows, and 18 test windows. Test and validation chunks are separated from
training windows by 1.5-second buffers, and feature history resets for each chunk.
Scaling is fitted on training data only. A minimum training-coverage rule was
added because the first split left only two Spider kick training windows; the
revised split retains nine.

Clean test chunks and paired copies with nominal 5 mm coordinate noise both
produced 17 correct predictions out of 18 (94.4% accuracy; macro F1 0.926). Noise
is added before recalculating derived features. These are same-recording results
with provisional video-title labels and edge trimming, not evidence of
recognition on unseen instructors or cameras. The small test and validation
sets and overlapping training windows limit the conclusions.

See [experiment details](docs/pose-classification.md) for commands, artifacts,
class mappings and limitations.

The small [pilot results snapshot](reports/lstm_pilot/README.md) is included in the repository; bulk data and trained model files remain local.

### Exploratory Feature Importance

Feature reliance was measured on the nine validation snippets using 20 repeated
permutations. For the LSTM, each selected feature's full time sequence and its
validity flag were moved together between snippets; time order was preserved.
Joint groups move all angle, lag, average and rate features for that joint.
Family groups move all features of one type.

| Feature family | LSTM mean macro-F1 drop | Random forest mean macro-F1 drop |
| --- | ---: | ---: |
| Lagged angles | 0.375 | 0.210 |
| Current joint angles | 0.344 | -0.010 |
| Trailing averages | 0.256 | -0.004 |
| Angle change per second | 0.164 | 0.053 |
| Lagged averages | 0.134 | 0.039 |

Larger positive drops indicate greater reliance by the fitted model. The LSTM's
largest joint-group effects were right hip (0.415), left hip (0.392), and left
elbow (0.328). The forest relied most on right hip (0.386) and right elbow (0.274).
The forest uses window-level mean, standard deviation, minimum, maximum and valid
fraction statistics, rather than the LSTM's ordered inputs.

These scores do not prove that an added feature improves performance over a model
retrained without it. Correlated features can substitute for each other, and
permutation can create unrealistic combinations. Small negative values do not
establish that a feature is harmful. Nine same-recording validation snippets are
too few for stable rankings; permutation standard deviations are not population
confidence intervals. Feature-set ablations should be compared on validation data
before drawing conclusions, leaving a final independent test set untouched.

### Name Analysis

Exercise names often combine a core movement with equipment-position modifiers,
support points, and additional actions. These parts may not contribute equally
to the movement category.

#### Reverse

In this library's terminology, “reverse” means performing the position at the
back end of the carriage. It may describe equipment position rather than a
different movement family. We can compare matched exercises with and without
“reverse” to test whether their angle patterns remain similar. A weak effect on
angles is a hypothesis, not an established result; camera viewpoint and movement
phase should be considered in the comparison.

#### Giant

“Giant” may have a limited contribution to the core movement category. We can
compare matched variations to test whether it changes joint-angle ranges or
motion patterns enough to justify a separate category. This remains a hypothesis.

#### Example: Giant side plank elbow and foot leg raise

- Core movement: side plank.
- Modifier: giant.
- Support points: elbow and foot.
- Additional action: leg raise.

For a broader movement label, side plank is the key phrase. The other components
can remain separate tags rather than automatically becoming separate classes.
Support points and the leg raise may still produce useful differences in the
features or movement sequence.


### Exploratory Two-Second Clustering

The first run used the completed 172-video processing snapshot. After trimming the first 10 and last 5 seconds and filtering for landmark coverage, 170 videos contributed 2,892 non-overlapping two-second windows, capped at 20 per video. Exercise names, IDs, and name-derived groups were excluded from clustering inputs.

Each window has 26 summary features: joint-angle means and standard deviations, mean absolute angle velocities, torso/body inclination, relative hip elevation, and ankle separation. Median imputation, percentile clipping, and standard scaling precede K-means. These summaries capture configuration and movement magnitude, but do not retain the order of frames within a window.

Among 2–10 clusters, two had the highest silhouette score (0.348). The split primarily reflects lower versus higher angle variability and velocity: 2,452 windows versus 440. Both contain bear-related examples, so these clusters should not yet be labeled as exercise families. Tracking noise can also increase apparent motion. The assignments were identical across three additional random seeds, which checks initialization stability rather than semantic validity.

![Two-second window clusters and video overview](docs/examples/clustering-2s.png)

The left panel shows windows; the right shows each video's mean window position, colored by its most frequent cluster. PCA displays approximately 38% of feature variance in two dimensions; clustering uses the full standardized feature space. Video averages discard ordering and can conceal multiple movement phases. Candidate plots for 3–10 clusters and representative frames are saved alongside the experiment for further inspection.

Run: `.venv/bin/python tools/pose/cluster_windows.py --library data/processed/library/20261122T180852Z/landmarks --output data/processed/experiments/clustering_2s_library`

Outputs include `window_clusters.csv`, `video_clusters.csv` (cluster proportions per video), `window_features.csv`, candidate scores, plots, representative frames, and preprocessing parameters. Use a new output folder for another run.


### Video-Level Angle Distributions

This experiment represents each video with 72 features: six duration-weighted 30-degree bin ratios and the 10th, 50th, and 90th angle percentiles for each of six joint angles, torso inclination, and body inclination. It uses the central 60% of each video, retaining every available frame within that interval. Missing measurements do not enter the ratios or percentiles. Videos require at least 60% average valid coverage across the eight measurements and at least 10% for every measurement. No missing-value imputation is used. Names, IDs, and coverage values are metadata, not clustering inputs.

Of 348 completed outputs in the snapshot, 165 passed the filters and 183 were excluded. This substantial exclusion can bias the sample toward well-tracked views. K-means runs on standardized features; among 2–10 clusters, two had the highest silhouette (0.206). Assignments were identical across three additional initialization seeds. Cluster 0 contains 113 videos and has horizontal-torso representatives such as Bear press and Bear wheelbarrow leg push. Cluster 1 contains 52 videos and has upright representatives such as Elevator split squat and Fifth lunge split squat. These are provisional interpretations, not verified categories.

![Video-level angle profiles, t-SNE display](docs/examples/video-profile-tsne.png)

Each point is one video. t-SNE is used only for display; clustering occurs in the 72-dimensional standardized feature space. Summaries discard temporal order and simultaneous joint relationships. Correlated ratio/percentile columns, rare bins, camera viewpoint, and tracking coverage can influence clusters. Candidate results for 3–10 clusters are also saved.

Script: `tools/pose/cluster_video_profiles.py`. Outputs: `data/processed/experiments/video_profiles_72/`, including video_features.csv, video_clusters.csv, coverage.csv, excluded.json, preprocessing parameters, plots, and a standalone explore.html with hover names and clickable exercise links. Four unit tests check duration weighting, missing-value denominators, angle boundaries, and percentile summaries.


### Joint Angle Variation

Added duration-weighted population standard deviation (`std_deg`) for each of the six joint angles and torso/body inclination. The video profile now has 80 features. Standard deviation measures spread in degrees; it does not measure speed or preserve movement order. Invalid observations are excluded from both the weighted mean and variance. Camera changes and tracking noise can also increase variation.

The comparison uses the same original 348-video snapshot and coverage thresholds, excluding bear and lunge groups as before. It retains 99 videos; the best silhouette score among 2–10 clusters selects 6 clusters. Outputs are under `data/processed/experiments/video_profiles_variation/`, including a separate Plotly HTML. The earlier 72-feature results remain available. Five feature tests pass, including a hand-calculated weighted standard deviation and zero variation for a constant angle.


### First Group Classification Baseline

Zhao et al. (2024) use four-second clips at 30 fps (120 frames), with 33 XYZ landmarks per frame and a CNN–LSTM. They split by video, holding out 25% for testing and 20% of the remaining training set for validation. Kim et al. (2023) acquire at 30 fps and classify single frames using 132 values (33 landmarks × XYZ and visibility), with dense layers of 128, 64, and 16 neurons. A moving average of the last ten predictions reduces flicker. Their joint angles and joint-distance changes support posture comparison and repetition counting, rather than the classifier input. Neither method section describes the angle-bin ratios or percentile features used in our exploratory pipeline, or a lower processing fps.

Sources: [Zhao et al.](https://www.researchgate.net/publication/381024848_Classification_of_Pilates_Using_MediaPipe_and_Machine_Learning), [Kim et al.](https://link.springer.com/chapter/10.1007/978-3-031-43950-6_1).

Our initial supervised baseline is a Random Forest using the 80 angle-distribution and standard-deviation features from nonoverlapping four-second snippets within the central 60% of each video. It uses all native-rate processed frames, duration-weighted; no additional fps subsampling or MediaPipe extraction is needed. This is a separate baseline, not a reproduction of either paper. Only groups with at least six recordings with usable snippets are retained. Elevator lunge is merged into lunge; ambiguous multi-group recordings are omitted. Training weights give equal total weight per video within each class and per class. Hyperparameters are fixed, without selecting on the test set.

After coverage filtering, the initial three classes are bear, lunge, and quadruped kick. There are 70 training videos (402 snippets) and 24 held-out videos (111 snippets), split once by video with seed 42. No video IDs or exact source hashes overlap across train/test. Bear has 39 train/13 test videos; lunge 23/8; quadruped kick 8/3.

Snippet accuracy is 90.1%, macro F1 0.781, compared with 64.0% accuracy for the most-frequent-class baseline. Averaging snippet probabilities within each test video gives 20/24 correct (83.3%), macro F1 0.726. Bear is correct for 11/13 videos, lunge 8/8, and quadruped kick 1/3. All four video errors confuse bear with quadruped kick. The small kick holdout and shared library/instructors limit interpretation; this does not demonstrate new-person generalization. Video-title labels and central trimming remain provisional, and there is no unknown class.

Script: `tools/pose/train_group_baseline.py`. Outputs: `data/processed/experiments/group_rf_baseline/`, with the saved model, source/split manifest, clip features, per-clip/per-video predictions, metrics and confusion matrix. Seven focused tests covering profile features, label resolution and video splitting pass.


### Four-Second CNN–LSTM Pilot

The sequence model uses 120 temporal samples × 33 landmarks × XYZ per four-second clip. It uses the Random Forest's source/test-video assignment, reserving 15 of its training videos for validation: 55 train, 15 validation, and 24 test videos. There are 332 train, 70 validation and 110 test clips; one test clip fails confidence coverage. World coordinates are hip-centered and torso-length normalized, with confidence masking, short-gap interpolation and training-only imputation/standardization. TimeDistributed Conv1D layers learn frame features, followed by an LSTM and a three-class softmax. This is inspired by Zhao et al., with a smaller architecture and additional preprocessing rather than an exact reproduction.

Early stopping finished after 18 epochs. Held-out clip accuracy is 89.1%, macro F1 0.669. Averaging clip probabilities per video gives 21/24 correct (87.5%) and macro F1 0.617: bear 13/13, lunge 8/8, quadruped kick 0/3. One kick video is predicted bear and two are predicted lunge. The Random Forest has lower overall video accuracy (83.3%) but higher macro F1 (0.726). The CNN–LSTM therefore does not improve performance across all groups. Differences in validation withholding and one coverage exclusion also limit a direct model comparison.

The next diagnostic is to inspect the kick holdout and its landmark coverage, labels, and predictions. The test split should remain fixed; repeated model selection should use validation data rather than these test results. This remains a small same-library evaluation with no unknown class or verified frame-level labels. Four sequence/split tests and the complete 50-test Python suite pass. Review artifacts are under `reports/group_cnn_lstm/`; the model and generated coordinates remain local.


### Excluding Ambiguous Multi-Label Videos

For the initial single-label classifier, we exclude videos that belong to more than one selected training category. Combination exercises may contain different movement phases, so assigning their entire sequence to one category would introduce ambiguous supervision. Catalog group labels are retained for reference, while a per-video `ignore` column records exclusion (`1` = exclude from training, `0` = not explicitly excluded). Category-level `use_in_training` remains a separate selection. Category counts describe all labeled catalog videos, including ignored examples; actual training counts must apply the ignore flag and coverage filters.

The initially excluded videos are Bear plank to pike combo (bear + plank to pike), Cobra plank to pike push up bear combo (bear + plank to pike), and Pissing bear froggy kick alt static (bear + quadruped kick). Future training-set construction should also reject any newly ambiguous overlap among selected categories. Previously saved experiment manifests and metrics remain historical snapshots.


### Selected Categories: Second Sequence Run

A new four-second CNN–LSTM run uses categories selected in `category_counts.csv` with strictly more than ten completed non-ignored, unambiguous recordings at snapshot time. Eligible categories are abdominal crunch, bear, Elevator lunge, quadruped kick and side plank. Plank to pike has exactly ten after ignored combinations are excluded, so is omitted; skating and runner lunge also have insufficient processed recordings in this snapshot.

Bear is capped at 20 explicitly listed basic/press/pulse/extended examples, chosen by names rather than visual review. One abdominal-crunch recording fails the coordinate-coverage threshold, leaving 10 abdominal crunch, 20 bear, 15 Elevator lunge, 14 quadruped kick and 18 side plank videos. This gives 77 usable recordings and 729 nonoverlapping four-second snippets: 405 training, 128 validation and 196 test. All snippets from a video stay in one split; exact source hashes are disjoint across splits. Videos under 30 seconds use the full available interval; longer recordings use the central 60%. Full-video extraction is unchanged.

Inputs and catalog snapshot are frozen in `data/processed/experiments/selected_groups_v2_inputs/`; training outputs are in `data/processed/experiments/selected_groups_cnn_lstm_v2/`. A supervisor records completion/failure and automatically writes learning curves, a held-out video confusion matrix, and README after training. Results are pending; the existing three-class metrics do not describe this new run. The background extraction queue continues prioritizing the remaining selected videos, followed by the rest of the library.


### Completed Extraction and Expanded Eight-Category Run

All 1,160 videos finished landmark extraction and the combined CSV/temporal feature stages completed. Final combination initially encountered a hidden directory left by an interrupted extraction; the combiner now skips hidden staging directories while continuing to validate visible completed sequences. A regression test covers this case.

The five-class selected-group run completed after 24 epochs with 92.9% held-out clip accuracy, macro F1 0.934, and 20/21 videos correct (95.2%), video macro F1 0.953. One quadruped-kick video was predicted as bear. All three abdominal-crunch, five bear, four Elevator-lunge and five side-plank test videos were correct; quadruped kick was correct for 3/4. This small same-library test does not establish unseen-person performance.

With full extraction available, a fresh dataset includes all eight selected categories. After coordinate-coverage filtering: abdominal crunch 21, bear 20, Elevator lunge 15, plank to pike 25, quadruped kick 14, runner lunge 46, side plank 71 and skating 14. The same name-selected 20 bears are retained. This gives 226 videos and 2,102 four-second snippets. Ignored multi-label recordings remain excluded. The model and preprocessing are unchanged, with whole-video train/validation/test separation, validation-loss early stopping and an unchanged 40-epoch maximum. Inputs are frozen at `data/processed/experiments/selected_groups_v3_inputs/`; outputs go to `data/processed/experiments/selected_groups_cnn_lstm_v3/`. The expanded class set and new split prevent a direct accuracy comparison with v2. Completed results follow below.


### Eight-Category CNN–LSTM Results

The expanded run completed after 31 epochs with validation-loss early stopping. Its 226 videos were split into 131 training, 35 validation and 60 test videos, contributing 1,191 training, 348 validation and 563 test four-second clips. Held-out clip accuracy is 86.5%, macro F1 0.853. Averaging clip probabilities per video gives 53/60 correct (88.3%), macro F1 0.860.

| Category | Correct test videos | Total test videos |
| --- | ---: | ---: |
| Abdominal crunch | 6 | 6 |
| Bear | 4 | 5 |
| Elevator lunge | 4 | 4 |
| Plank to pike | 7 | 7 |
| Quadruped kick | 2 | 4 |
| Runner lunge | 8 | 12 |
| Side plank | 18 | 18 |
| Skating | 4 | 4 |

![Eight-category learning curves](reports/selected_groups_cnn_lstm_v3/learning_curves.png)

![Eight-category video confusion matrix](reports/selected_groups_cnn_lstm_v3/video_confusion_matrix.png)

The seven video errors are Assisted froggy kick and Froggy kick right MPC → plank to pike; Bear pulse → plank to pike; Runner lunge 2 pulse, Runner lunge deep pulse, and Runner lunge pulse → Elevator lunge; Runner lunge stay hinge double kick and twist → side plank. Three of four runner-lunge errors are pulse variations predicted as Elevator lunge. This suggests an area for validation-set diagnostics, rather than establishing the cause. Shared poses, camera viewpoint, tracking errors, and reduced movement range are possible explanations that need inspection.

Several categories have only four to seven test recordings. Perfect recall in those groups is therefore provisional, and does not demonstrate performance on unseen people or independent recordings. There is no unknown class. These eight-class scores are not directly comparable to the earlier five-class scores because both the classes and split changed. Any subsequent tuning should use validation data; preserve these test results as a fixed experiment rather than selecting models from repeated test checks.

Review artifacts are saved in `reports/selected_groups_cnn_lstm_v3/`: metrics, history, selection/run configuration, clip split manifest, held-out clip/video predictions and plots. The trained Keras model and full processed dataset remain local.
