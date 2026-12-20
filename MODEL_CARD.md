# MediScan Model Card — Normal vs Lung Opacity (chest X-ray)

> **Educational/research prototype. Not clinically validated. Not a medical device. Must not be used for independent diagnosis or treatment decisions.**

## Model
Ensemble (mean of probabilities) of two ImageNet-pretrained CNNs fine-tuned with transfer learning: **ResNet50** (torchvision `IMAGENET1K_V2`) and **EfficientNet-B0** (`IMAGENET1K_V1`). New head: Dropout(0.3) + Linear(·, 2). Positive class = **Lung Opacity**. Decision threshold 0.47 (chosen on validation).

## Intended use / not intended
- Intended: coursework/research demonstration of transfer learning, evaluation and Grad-CAM explainability on a public dataset.
- Not intended: clinical use, screening, triage, diagnosing pneumonia, or any use on populations/devices outside this dataset.

## Data
- RSNA Pneumonia Detection Challenge, Stage 2 public labelled training set: 26,684 patients (DICOM).
- Labels aggregated per patient (max of `Target`). Detailed classes: Normal 8,851; No Lung Opacity / Not Normal 11,821; Lung Opacity 6,012.
- **Task used: Normal (0) vs Lung Opacity (1).** The 11,821 "No Lung Opacity / Not Normal" patients were **excluded** from training, validation and test (project decision; they are used only for a separate out-of-scope check).
- Split: patient-level stratified 70/15/15 of all patients (seed 42), then filtered: **train 10,404 / val 2,236 / test 2,223**. No patient overlap (asserted).
- "Lung Opacity" means opacity annotated in the challenge labels; it is not independent confirmation of a clinical pneumonia diagnosis. "Normal" is the dataset's Normal class, not a guarantee of health.

## Preprocessing and augmentation
Pixel data read with PyDICOM (MONOCHROME1 inverted if present), resized to 320×320 (INTER_AREA), replicated to 3 channels, ImageNet mean/std normalisation (a pretrained-weights convention; not tuned to X-rays). No histogram equalisation. Training-only augmentation: rotation ±7°, translation ≤5%, scale 0.95–1.05, brightness/contrast ±10%; no horizontal flip.

## Training
Adam; class-weighted CrossEntropy with label smoothing 0.05; ReduceLROnPlateau on validation AUC; batch size 32; mixed precision; seed 42; Tesla T4. Stage 1: head only (lr 1e-3, 2 epochs). Stage 2: last block(s) unfrozen with early stopping (ResNet50 layer4, lr 1e-4; EfficientNet-B0 features 6–8, lr 2e-4), up to 8 epochs. Best checkpoint by validation ROC-AUC. Training time ≈ 8.3 min (ResNet50) and 8.7 min (EfficientNet-B0). Test set used once, for reporting. Epochs actually run: ResNet50 9 (2 head + 7 fine-tune; slightly below the brief's 10–20 range because early stopping ended stage 2), EfficientNet-B0 10 (2 + 8).

## Results (held-out test, n = 2,223; Lung Opacity = 902, Normal = 1,321)
| Model | Threshold | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| ResNet50 | 0.37 | 0.943 | 0.923 | 0.938 | 0.946 | 0.930 | 0.983 |
| EfficientNet-B0 | 0.59 | 0.950 | 0.959 | 0.915 | 0.974 | 0.936 | 0.983 |
| **Ensemble (final)** | **0.47** | **0.952** | **0.950** | **0.930** | **0.967** | **0.940** | **0.987** |

Ensemble confusion matrix (rows true, cols predicted): Normal 1277 / 44; Opacity 63 / 839. Final model selected on validation AUC (ResNet50 0.979, EfficientNet-B0 0.982, ensemble 0.984).
Accuracy target (>85%) is met **for this binary Normal-vs-Opacity task only**.

### Confidence intervals, projection check and sweep
- **95% bootstrap CIs** (1,000 resamples of test patients, ensemble, threshold 0.47): accuracy 0.943–0.960; recall 0.913–0.947; specificity 0.956–0.975; ROC-AUC 0.982–0.991. They reflect sampling variation of this one split only.
- **AP vs PA (DICOM ViewPosition), ensemble:** AP n=932 (76% opacity): accuracy 0.941, recall 0.968, specificity 0.856, AUC 0.987. PA n=1,291 (15% opacity): accuracy 0.960, recall 0.792, specificity 0.989, AUC 0.965. Projection is strongly tied to the label in this dataset and the model behaves differently by view (more false alarms on AP, more misses on PA); the cause is untested. PA recall rests on 192 positive cases.
- **Hyperparameter sensitivity check:** EfficientNet-B0, one factor at a time, shortened protocol, validation AUC only; 9 of 10 planned runs completed (strong augmentation did not finish). All settings fell within 0.9797–0.9829 validation AUC (best: lr 5e-4, +0.0016 over baseline). Two baseline seeds differed by 0.00005, too few runs to estimate noise, so no difference is claimed as significant. Final models were not changed.

## Inference latency
Tesla T4, batch 1, 320×320, forward pass only (no file decoding/preprocessing, no Grad-CAM), 5 warm-up + 50 runs: ResNet50 23.9 ms mean / 21.4 ms median; EfficientNet-B0 26.0 / 25.9 ms (ensemble ≈ sum, ~50 ms). Grad-CAM latency and CPU latency were not measured in the notebook; the app displays a single-run measurement per prediction.

## Explainability
Grad-CAM (custom, last conv block) examples saved in `gradcam/` (10 images: 3 TP, 2 TN, 3 FP, 2 FN). In the true positives the highest-activation regions fall over lung fields. Some negatives and false negatives show activation near image borders, markers or lines/wires. Grad-CAM indicates where the class score is sensitive; it does not show clinical reasoning or causality.

## Limitations (observed unless marked hypothesis)
- **Out-of-scope pathology (measured):** on 1,780 held-out "No Lung Opacity / Not Normal" patients — never trained on — the ensemble flagged **66.1%** as opacity. Positive outputs must not be read as pneumonia; other abnormalities cause positives.
- Easier task: results exclude the hard negatives, so they overstate performance on an unselected population. For the earlier unfiltered task (Target 0 vs 1, ResNet50 224px) accuracy was 79.7% and ROC-AUC 0.873.
- Single dataset/source, single split, single seed; no external validation; no confidence intervals computed.
- Label noise is known in RSNA labels (derived from radiologist annotations).
- **Hypothesis, not tested:** the model may use non-anatomical cues (borders, markers, support devices, "portable" annotations); several false positives were portable-style films. An AP vs PA breakdown is reported above (observed disparity, untested cause). Image-quality analysis, demographic or scanner subgroup analysis and a quantitative spurious-feature test were **not done**.
- Resizing 1024→320 loses fine detail. ImageNet normalisation is not X-ray specific.

## Ethical considerations
Medical-imaging models can fail silently on groups, devices and settings absent from training data; no demographic breakdown was possible or performed (no subgroup labels analysed). Outputs could cause false reassurance (false negatives: 63 of 902 opacity cases here) or unnecessary alarm (false positives). Any real use would require clinical validation, regulatory review and clinician oversight. Patient data are from a public challenge dataset and must be used under its terms.

## Status of project items
MLflow: both training runs and the final ensemble were logged to a local MLflow store from the recorded results (`log_to_mlflow.py`); runs were not tracked live during training. Pending: public deployment URL (files prepared). Not done: image-quality and demographic subgroup analysis. The hyperparameter sweep logged 9 of 10 planned runs and the sweep was logged to MLflow after the fact.
