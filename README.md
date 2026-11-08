# AI-Based Skin Abnormality Screening & Clinical Triage System
**Team Aurora** — Pre-Diagnostic Smartphone Dermatology Screening & Decision Support Engine

An end-to-end **Multimodal Computer Vision + Clinical Triage** system built with **PyTorch (`ConvNeXt-Tiny`)**, **OpenCV**, and **Grad-CAM**. Designed specifically for everyday smartphone photos, the system evaluates image quality, classifies skin lesions across 6 clinical categories, calibrates confidence scores via Temperature Scaling, and determines **how urgently a user should consult a dermatologist**.

---

## System Architecture (5-Step Clinical Pathway)
1. **OpenCV Image Quality Gatekeeper:** Computes Laplacian Variance (focus/blur check) and HSV Value histograms (underexposure & flash glare rejection) before inference.
2. **Lesion-Safe Preprocessing (`256x256`):** Applies fine-kernel (`5x5`) morphological BlackHat hair removal (`DullRazor` + Telea inpainting) and **Shades-of-Gray Color Constancy** to neutralize indoor/outdoor lighting shifts.
3. **Gated Multimodal Fusion (`ConvNeXt-Tiny` + Clinical Symptom Encoder):**
   - **Visual Branch:** Extracts 768-d representations using 4-View Test-Time Augmentation (TTA).
   - **Clinical Metadata Branch:** Encodes 8 patient-answerable attributes (`itch`, `grew`, `hurt`, `changed`, `bleed`, `elevation`, `age`, and anatomical `region` -> 22-d vector).
   - **Modality Dropout (15%):** Enables seamless **Image-Only inference** when users upload only a photo with zero metadata, while leveraging symptoms when provided.
4. **Confidence Calibration & Uncertainty Abstention:** Post-hoc L-BFGS **Temperature Scaling ($T = 1.432$)** and Normalized Shannon Entropy thresholding trigger an `⚪ INCONCLUSIVE` state when visual features are ambiguous.
5. **Safety-First Triage Matrix & Grad-CAM Explainability:** Triggers a priority referral whenever the **Cumulative High-Risk Probability (`ACK + BCC + MEL + SCC`) reaches >= 25.0%** or ABCDE evolution symptoms are reported, accompanied by a pixel-level Grad-CAM attention heatmap.

---

## Experimental Progression & Validation Benchmarks (PAD-UFES-20 Smartphone Dataset)

| Development Phase | Resolution & Architecture | Overall Accuracy (4x TTA) | Peak Val Accuracy | Macro Recall (Sensitivity) | Macro F1-Score | Melanoma (`MEL`) Recall | Squamous Cell (`SCC`) Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline v1** | `224x224` ConvNeXt-Tiny (1:1 Oversampling) | `70.2%` | `70.2%` | `73.5%` | `0.697` | `80.0%` | `64.1%` (0.388 F1) |
| **Phase 1 (Upgraded Vision)** | `256x256` ConvNeXt-Tiny + Lesion-Safe DullRazor + Sqrt Sampling + Smoothed Focal Loss | `79.6%` | `79.6%` | `77.9%` | `0.767` | **`90.0%`** (0.818 F1) | `51.3%` (0.519 F1) |
| **Phase 2A (Multimodal Fusion)** | `256x256` ConvNeXt-Tiny + 22-d Clinical Metadata Branch + Modality Dropout | **`80.7%`** | **`82.6%`** | **`77.9%`** | **`0.771`** | `80.0%` (0.800 F1) | **`64.1%`** (0.568 F1) |

### Per-Class Performance Breakdown (Phase 2A Multimodal Checkpoint)
| Code | Clinical Category | Risk Classification | Precision | Recall (Sensitivity) | F1-Score | Validation Support |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **`ACK`** | Actinic Keratosis | Pre-Malignant | `0.856` | `85.6%` | `0.856` | 146 |
| **`BCC`** | Basal Cell Carcinoma | Malignant | `0.868` | `81.7%` | `0.841` | 169 |
| **`MEL`** | Cutaneous Melanoma | High-Risk Malignant | `0.800` | `80.0%` (90.0% Phase 1) | `0.800` | 10 |
| **`NEV`** | Melanocytic Nevus (Mole) | Benign | `0.792` | `77.6%` | `0.784` | 49 |
| **`SCC`** | Squamous Cell Carcinoma | Malignant | `0.510` | `64.1%` | `0.568` | 39 |
| **`SEK`** | Seborrheic Keratosis | Benign | `0.771` | `78.7%` | `0.779` | 47 |

---

## Clinical Triage Decision Tiers
- 🔴 **Urgent Medical Evaluation (Within 24–48 Hours):** Triggered by systemic or acute infection red flags (fever, pus, rapidly spreading warmth).
- 🟠 **Priority Dermatologist Evaluation (Within 1–2 Weeks):** Triggered if top prediction is malignant/pre-malignant, Cumulative High-Risk Score >= 25.0%, or lesion is actively bleeding/evolving.
- 🟡 **Routine Consultation (Within 2–4 Weeks):** Visually benign pattern that has persisted > 3 weeks or causes localized itching/tenderness.
- 🟢 **Low Current Risk — Self-Monitor (Re-Scan in 30 Days):** High-confidence benign match (`NEV` or `SEK`) with zero red-flag symptoms.
- ⚪ **Inconclusive / Abstain:** Top calibrated confidence < 55.0%, high entropy, or failed OpenCV image quality check.

> **Medical Disclaimer:** This repository is a pre-diagnostic screening and triage research prototype and is not a substitute for an in-person dermatological examination or biopsy.
