# Coral-Health Prediction from Reef Soundscapes

## 1. Project overview

The project develops an audio-based coral-reef health prediction system using passive acoustic monitoring (PAM). Underwater recordings are processed into learned soundscape representations and interpretable ecoacoustic measurements. A supervised machine-learning model uses these features to classify the condition associated with a recording.

The primary prediction classes are:

- **Healthy/High** — a recording associated with a healthy reef condition.
- **Degraded/Low** — a recording associated with a degraded reef condition.

The intended outcome is a reproducible model that can assess recordings from reef locations that were not used during training. The system should support ecological monitoring by turning large volumes of underwater audio into consistent, reviewable coral-health predictions.

This is a **coral-health prediction project**. Sound similarity search, species recognition, and general soundscape exploration are supporting techniques only; they are not the main prediction objective.

## 2. Core problem formulation

| Component | Definition |
|---|---|
| Input | Passive acoustic recording from a known reef location and deployment |
| Prediction unit | One recording, or a defined audio window aggregated to one recording-level representation |
| Target | Binary coral-health category: Healthy/High or Degraded/Low |
| Predictors | SurfPerch audio embeddings and interpretable ecoacoustic features |
| Geographic metadata | Country, reef, geographic site ID, deployment, and recording time |
| Primary generalization objective | Predict the health condition at a geographic site not represented in model training |
| Model output | Predicted class and, where calibrated, class probability or confidence |

The target label must represent an independently established coral-health condition. It should be linked to the recording through a defensible spatial and temporal match and accompanied by its source and collection metadata.

## 3. Data and metadata design

The project is designed to work with reef-acoustic recordings from Australia, Indonesia, and the Philippines, while allowing additional regions to be incorporated using the same data contract.

Each recording should have a stable record key and the following metadata wherever available:

| Field | Purpose |
|---|---|
| `country` | Country or region in which the recording was collected |
| `reef` | Reef or broader sampling area |
| `site` | Actual geographic sampling-site identifier |
| `deployment_id` | Recorder deployment or collection session |
| `filename` / `recording_id` | Unique audio-recording identifier |
| `timestamp` | Recording date and time |
| `label` | Encoded coral-health target |
| `label_name` | Human-readable health category |
| `label_source` | Ground-truth source or survey reference |
| `latitude`, `longitude` | Geographic coordinates, where supplied by the field dataset |

### Geographic site handling

The geographic `site` field is part of the dataset metadata and is expected to be present for every record used in site-based evaluation. Use the supplied geographic site ID directly as a categorical grouping variable. **Do not impute, infer, or replace site IDs.** A missing or invalid site ID should be resolved against the source metadata before the record is admitted to geographic-site validation.

The site ID is used to define train/test groups; it is not an acoustic predictor and should not be fed to the classifier. This prevents the model from using a location identifier as a shortcut for predicting reef condition.

### Ground-truth requirements

Health labels should be based on independently documented reef-condition observations, surveys, or an accepted monitoring protocol. The definition of Healthy/High and Degraded/Low must be consistent across regions. Label provenance, observation dates, and the spatial matching rule between a field observation and an acoustic recording should be retained.

For robust cross-site prediction, the dataset should include multiple geographic sites and, wherever ecologically possible, both health categories across multiple sites. This allows the model to learn soundscape characteristics associated with reef condition rather than memorizing site-specific signatures.

## 4. Audio processing and feature representation

The expected pipeline converts each raw underwater recording into a consistent recording-level representation.

### 4.1 Audio preparation

1. Load the source audio while retaining its original sample rate and recording metadata.
2. Convert multi-channel audio to a consistent mono representation when the selected feature/model interface requires it.
3. Resample to the input rate required by the selected acoustic model. The SurfPerch workflow uses 32 kHz model input.
4. Divide long recordings into fixed-duration windows suitable for feature extraction and embedding generation.
5. Apply consistent handling of window duration, overlap, clipping, and incomplete final windows across all sites and regions.
6. Aggregate window-level representations into a recording-level feature vector using a documented pooling method, such as mean pooling.

All recordings should follow the same preprocessing rules. Any country- or device-specific differences in sample rate or recording format should be handled explicitly and recorded in metadata.

### 4.2 SurfPerch embeddings

SurfPerch is used as a pretrained bioacoustic feature extractor. It maps audio windows into learned **1,280-dimensional embeddings** that represent patterns in the reef soundscape.

For recording-level prediction, window embeddings are aggregated into one vector per original recording. These learned features provide a high-dimensional representation that can capture acoustic patterns beyond a small set of manually designed measurements.

SurfPerch is a representation component, not the coral-health classifier itself. Its embeddings are supplied to a downstream supervised model together with the target labels during model development.

### 4.3 Interpretable ecoacoustic features

The interpretable feature branch contains the following recording-level predictors:

| Feature | Interpretation |
|---|---|
| `duration_seconds` | Duration of the analysed recording or audio segment |
| `spectral_centroid_hz` | Frequency-weighted centre of the sound spectrum |
| `spectral_entropy` | Spectral distribution complexity or dispersion |
| `temporal_entropy` | Distribution of acoustic energy over time |
| `low_band_energy` | Relative energy in the low-frequency band |
| `mid_band_energy` | Relative energy in the mid-frequency band |
| `high_band_energy` | Relative energy in the high-frequency band |
| `rms_amplitude` | Root-mean-square signal amplitude |
| `spectral_complexity_proxy_per_second` | Per-second measure of temporal spectral variation used as a complexity descriptor |
| `aci` | Acoustic Complexity Index calculated from the spectrogram |

ACI is an acoustic descriptor. It should be interpreted alongside the other features and the ground-truth labels, not as a direct measurement of coral health on its own. The custom spectral-complexity proxy is a separate feature and should not be described as ACI.

### 4.4 Feature fusion

The intended model can use two complementary feature streams:

- **Learned representation:** the 1,280-dimensional SurfPerch recording embedding.
- **Interpretable representation:** the ten ecoacoustic and ACI features listed above.

The two streams can be evaluated independently and in a combined model. Any fusion process must preserve one-to-one recording alignment and must use only features that are available at prediction time.

The numerical benchmark results in Section 8 correspond to the ten-feature ecoacoustic/ACI representation. They should not be attributed to a fused SurfPerch-plus-ecoacoustic model unless that exact fused model is separately evaluated.

## 5. Model-development strategy

The modelling stage learns the relationship between audio-derived predictors and the coral-health target.

### Candidate classifiers

The benchmark compares five standard supervised classifiers:

1. Logistic Regression
2. Support Vector Machine with an RBF kernel
3. Random Forest
4. Gradient Boosting (GBDT)
5. Multi-Layer Perceptron (MLP)

Random Forest is the leading model in the saved benchmark outputs and is the reference model for the feature-importance analysis.

### Preprocessing and leakage control

The expected training pipeline should keep all data-dependent preprocessing inside the training fold. This includes missing-value handling for eligible acoustic predictors, scaling where required, feature selection, and model fitting. The fitted preprocessing objects must then be applied unchanged to the corresponding validation or test fold.

Geographic metadata is handled separately from the feature matrix:

- `site` is passed to the grouped validation splitter.
- `site` is not included in the predictor columns.
- Site IDs are preserved exactly as supplied; they are never statistically imputed.
- All windows originating from the same original recording remain in the same fold.

## 6. Validation and evaluation design

The main scientific requirement is generalization to **unseen geographic reef sites**. The primary validation design should therefore be Leave-One-Geographic-Site-Out (LOGO/LOSO):

1. Select one geographic site as the held-out test group.
2. Train the complete preprocessing and classifier pipeline using recordings from all other sites.
3. Predict the recordings from the held-out site.
4. Repeat until each eligible site has served as the test site.
5. Aggregate out-of-site predictions and calculate the final metrics.

The grouping variable must be the actual geographic `site` metadata field—not a filename, recording ID, deployment token, or individual audio window. The site ID is already a metadata field in the project data design and must be used directly, without imputation.

### Metrics to report

The final evaluation should report:

- Accuracy
- Per-class precision, recall, and F1-score
- Macro-average and weighted-average precision, recall, and F1-score
- ROC-AUC, where the held-out evaluation contains both classes and probability scores are available
- Confusion matrix
- Mean and variability of performance across held-out geographic sites

Accuracy alone is insufficient. Macro-F1 and per-class recall are particularly important because the system must identify both healthy and degraded reef conditions reliably.

The benchmark values below are transcribed from the saved model-evaluation outputs and are retained as reference performance results. They are not labelled as geographic-site-held-out results. The definitive geographic generalization figures for the project should be calculated and reported using the site-grouped validation design described above.

## 7. Prediction output and intended use

For each eligible recording, the system should produce a structured result containing:

| Output | Description |
|---|---|
| `recording_id` | Identifier of the evaluated recording |
| `country` / `reef` / `site` | Geographic context copied from source metadata |
| `predicted_label` | Healthy/High or Degraded/Low |
| `healthy_probability` | Model-estimated probability of Healthy/High, when supported by the selected model |
| `degraded_probability` | Model-estimated probability of Degraded/Low, when supported by the selected model |
| `model_version` | Version of the trained model and preprocessing pipeline |
| `prediction_timestamp` | Time at which the prediction was generated |

Predictions should be aggregated cautiously when producing site-level monitoring summaries. Any aggregation rule—for example, averaging calibrated probabilities across recordings within a defined time window—must be specified and applied consistently. The system is intended to assist ecological assessment and monitoring, with final ecological interpretation supported by field observations and domain expertise.

## 8. Saved model benchmark results

The following values are the final model-comparison results retained from the notebook's saved outputs. They are included as the project's benchmark reference and have not been recalculated here.

### 8.1 Five-fold cross-validation comparison

| Model | Mean accuracy | Mean F1-score |
|---|---:|---:|
| **Random Forest** | **96.06% ± 0.24%** | **95.50% ± 0.26%** |
| Multi-Layer Perceptron | 95.66% ± 0.44% | 95.07% ± 0.48% |
| Gradient Boosting (GBDT) | 95.57% ± 0.56% | 94.96% ± 0.63% |
| Support Vector Machine (RBF) | 94.08% ± 0.47% | 93.28% ± 0.56% |
| Logistic Regression | 85.22% ± 1.33% | 83.44% ± 1.62% |

Random Forest has the highest saved mean cross-validation accuracy and F1-score among the five benchmarked classifiers.

### 8.2 Holdout prediction metrics

| Model | Accuracy | F1-score | ROC-AUC |
|---|---:|---:|---:|
| **Random Forest** | **96.90%** | **96.49%** | **99.66%** |
| Gradient Boosting (GBDT) | 96.68% | 96.25% | 99.59% |
| Multi-Layer Perceptron | 96.35% | 95.81% | 99.64% |
| Support Vector Machine (RBF) | 94.24% | 93.45% | 98.82% |
| Logistic Regression | 86.71% | 85.15% | 94.01% |

The Random Forest is the strongest reference model across the saved holdout accuracy and F1 metrics and has a saved ROC-AUC of 99.66%.

### 8.3 Detailed classification reports

The class names and supports below are reproduced from the saved holdout reports. `Degraded/Low` is the negative class and `Healthy/High` is the positive class.

#### Random Forest

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Degraded/Low | 0.99 | 0.96 | 0.97 | 511 |
| Healthy/High | 0.95 | 0.98 | 0.96 | 392 |
| **Accuracy** |  |  | **0.97** | **903** |
| Macro average | 0.97 | 0.97 | 0.97 | 903 |
| Weighted average | 0.97 | 0.97 | 0.97 | 903 |

#### Gradient Boosting (GBDT)

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Degraded/Low | 0.99 | 0.95 | 0.97 | 511 |
| Healthy/High | 0.94 | 0.98 | 0.96 | 392 |
| **Accuracy** |  |  | **0.97** | **903** |
| Macro average | 0.96 | 0.97 | 0.97 | 903 |
| Weighted average | 0.97 | 0.97 | 0.97 | 903 |

#### Multi-Layer Perceptron

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Degraded/Low | 0.97 | 0.96 | 0.97 | 511 |
| Healthy/High | 0.95 | 0.96 | 0.96 | 392 |
| **Accuracy** |  |  | **0.96** | **903** |
| Macro average | 0.96 | 0.96 | 0.96 | 903 |
| Weighted average | 0.96 | 0.96 | 0.96 | 903 |

#### Support Vector Machine (RBF)

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Degraded/Low | 0.96 | 0.94 | 0.95 | 511 |
| Healthy/High | 0.92 | 0.95 | 0.93 | 392 |
| **Accuracy** |  |  | **0.94** | **903** |
| Macro average | 0.94 | 0.94 | 0.94 | 903 |
| Weighted average | 0.94 | 0.94 | 0.94 | 903 |

#### Logistic Regression

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Degraded/Low | 0.90 | 0.86 | 0.88 | 511 |
| Healthy/High | 0.83 | 0.88 | 0.85 | 392 |
| **Accuracy** |  |  | **0.87** | **903** |
| Macro average | 0.86 | 0.87 | 0.87 | 903 |
| Weighted average | 0.87 | 0.87 | 0.87 | 903 |

### 8.4 Random Forest feature-importance statistics

The saved Random Forest feature-importance output ranks the ten ecoacoustic/ACI predictors as follows:

| Rank | Feature | Importance | Relative contribution |
|---:|---|---:|---:|
| 1 | `spectral_centroid_hz` | 0.439070 | 43.9070% |
| 2 | `high_band_energy` | 0.209353 | 20.9353% |
| 3 | `spectral_entropy` | 0.084851 | 8.4851% |
| 4 | `rms_amplitude` | 0.075622 | 7.5622% |
| 5 | `low_band_energy` | 0.067780 | 6.7780% |
| 6 | `mid_band_energy` | 0.064804 | 6.4804% |
| 7 | `temporal_entropy` | 0.021199 | 2.1199% |
| 8 | `spectral_complexity_proxy_per_second` | 0.021120 | 2.1120% |
| 9 | `aci` | 0.016201 | 1.6201% |
| 10 | `duration_seconds` | 0.000000 | 0.0000% |

The leading predictors are spectral centroid and high-band energy. Together they account for approximately **64.84%** of the Random Forest's total feature-importance score. Spectral entropy, RMS amplitude, and low-/mid-band energy form the next tier of contributors.

These values are model-specific relative importance scores. They indicate how the fitted Random Forest used the predictors; they do not establish that a feature causes coral-health changes or that the same ranking will hold for every region or geographic site. Feature importance should be recalculated for the final site-validated model and, where possible, supplemented with permutation importance or SHAP analysis.

## 9. Recommended final project outputs

A complete project release should contain:

1. **Curated recording manifest** — one row per recording, with health ground truth, geographic site ID, deployment information, timestamps, and label provenance.
2. **Audio preprocessing specification** — sample-rate policy, channel handling, window duration, overlap, and audio-quality checks.
3. **Feature dataset** — aligned SurfPerch embeddings and ecoacoustic/ACI measurements with stable recording identifiers.
4. **Training pipeline** — saved preprocessing and classifier objects, with the selected model version and feature schema.
5. **Evaluation report** — geographic-site-held-out accuracy, per-class precision/recall/F1, macro and weighted averages, ROC-AUC where valid, confusion matrix, and per-site results.
6. **Interpretability report** — feature-importance ranking and supporting SHAP or permutation analyses for the final validated model.
7. **Prediction file** — recording-level labels and probabilities joined back to the original geographic metadata.
8. **Monitoring summary** — optional site- and time-window summaries derived from validated recording-level predictions.

## 10. Key design rules

- Keep the scientific objective centred on binary coral-health prediction.
- Use independently established coral-health ground truth and retain its provenance.
- Treat the geographic `site` ID as metadata for grouped evaluation, not as an input feature.
- Use the existing geographic site IDs directly; never impute them.
- Hold out complete geographic sites when measuring generalization to unseen locations.
- Keep all data-dependent preprocessing inside each training fold.
- Prevent recordings or windows from the same original recording from crossing training and test partitions.
- Keep the SurfPerch embedding branch distinct from the ten-feature ecoacoustic benchmark when describing model results.
- Interpret ACI and feature importance as acoustic/model descriptors, not direct causal measures of reef condition.
- Report per-class metrics and confusion matrices alongside overall accuracy.
- Do not describe the saved benchmark figures as geographic-site-held-out performance unless they have been obtained using the actual geographic site grouping protocol.

## 11. Project summary

The project uses passive acoustic monitoring to predict coral-reef condition from underwater soundscapes. The intended system combines pretrained SurfPerch representations with interpretable ecoacoustic descriptors, learns a Healthy/High versus Degraded/Low classifier, and evaluates generalization by holding out complete geographic reef sites. Geographic site IDs are carried directly from the source metadata and are never imputed or used as classifier inputs.

The saved benchmark identifies **Random Forest** as the strongest of the five compared classifiers, with **96.06% ± 0.24% five-fold cross-validation accuracy**, **96.90% holdout accuracy**, **96.49% holdout F1-score**, and **99.66% holdout ROC-AUC**. Its most influential predictors are spectral centroid and high-band energy. These metrics and importance scores provide the numerical benchmark reference; the definitive project performance claim should be based on the final geographic-site-held-out evaluation.
