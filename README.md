# AI-Based Skin Abnormality Screening & Clinical Triage System

An end-to-end computer vision and clinical decision support pipeline built with **PyTorch (`ConvNeXt-Tiny`)**, **OpenCV**, and **Grad-CAM** to screen smartphone skin lesion images and provide confidence-calibrated triage guidance.

## Key Features
- **Pre-Inference Quality Gatekeeper:** Laplacian variance blur detection and HSV glare/exposure checks.
- **Lesion-Safe Preprocessing:** Fine-kernel morphological hair removal (`DullRazor`) + Shades-of-Gray color constancy at `256x256`.
- **Sensitivity-Optimized Training:** Square-root balanced sampling + Label-Smoothed Sensitivity Focal Loss + 4-View Test-Time Augmentation (TTA).
- **Post-Hoc Confidence Calibration:** L-BFGS Temperature Scaling ($T = 1.432$) for reliable probability estimation.
- **Clinical Decision & Triage Engine:** Combines cumulative high-risk probability (`>= 25%` threshold), normalized Shannon entropy, and red-flag symptoms (`ABCDE` evolution, systemic signs, persistence) with Grad-CAM explainability.

## Baseline Validation Performance (PAD-UFES-20 Smartphone Dataset)
- **Overall Accuracy (4x TTA):** `79.6%`
- **Macro Recall (Sensitivity):** `77.9%` | **Macro F1-Score:** `0.767`
- **Melanoma (`MEL`) Sensitivity:** `90.0%` (`F1: 0.818`)
- **Actinic Keratosis (`ACK`) Sensitivity:** `85.6%` (`F1: 0.839`)
- **Benign Nevus (`NEV`) Sensitivity:** `81.6%` (`F1: 0.808`)
- **Basal Cell Carcinoma (`BCC`) Sensitivity:** `79.9%` (`F1: 0.813`)
- **Seborrheic Keratosis (`SEK`) Sensitivity:** `78.7%` (`F1: 0.804`)
