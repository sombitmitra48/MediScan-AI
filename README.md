---
title: MediScan
emoji: 🫁
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# MediScan — Normal vs Lung Opacity (chest X-ray)

Educational/research prototype: an ensemble of ResNet50 and EfficientNet-B0 (transfer learning, PyTorch) with Grad-CAM explanations, trained on the public RSNA Pneumonia Detection Challenge (Stage 2) labels, Normal vs Lung Opacity only.

**Not a medical device. Not clinically validated. Do not use for diagnosis or treatment. Do not upload identifiable patient data.**

Held-out test (2,223 patients, Normal vs Lung Opacity): accuracy 95.2%, ROC-AUC 0.987. The model was never trained on "No Lung Opacity / Not Normal" patients and flagged about 66% of those held-out cases as opacity, so a positive output does not mean pneumonia. See the model card for details.
