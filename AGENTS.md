# AGENTS.md — Assignment #4: Deep Face Recognition Pipeline
**Course:** Image Based Biometry (IBB), Faculty of Computer and Information Science, University of Ljubljana

## 1. Your Role & Guardrails
You are assisting a university student with a biometrics assignment graded on:
- **Solution quality & ingenuity (1.0 pt)**
- **2-page report (1.5 pts)**
- **Oral defense & understanding (2.5 pts — 50% of the grade)**

Because half of the grade depends on the oral defense:
- **Optimize for clarity over cleverness:** Favor clean, transparent, easy-to-trace code over opaque wrappers or dense abstractions. Briefly explain *why* each nontrivial step (color conversion, alignment, normalization, metric calculation) is implemented that way.
- **Encourage defensible ingenuity:** Guide the student toward thoughtful choices they can explain (e.g., comparing raw crops vs. 5-point aligned crops, motivating their second recognition model, or analyzing specific failure cases) rather than overcomplicating the codebase.
- **Never fabricate results:** Do not invent IoU scores, Rank-1/Rank-5 numbers, CMC curves, or experimental observations. Only help analyze, plot, or tabulate outputs actually produced by the student's scripts.
- **No silent shortcuts:** If a detector misses a face or a library throws a shape/device error, surface it clearly and fix the root cause instead of filtering out failing samples.

## 2. Assignment Requirements & Hard Constraints
Extend the Assignment #3 face recognition pipeline with deep-learning (DL) models using the **same CelebA-HQ subset and split**.

### Face Detection (Experiment I)
- Keep the **Viola-Jones (VJ)** baseline from Assignment #3.
- Add **at least two** pretrained DL face detectors (defaults: **YOLO** with face weights from Eučilnica and **InsightFace**'s detector).
- Evaluate and report **Intersection over Union (IoU)** alongside Assignment #3's IoU results.

### Feature Extraction (Experiments II & III)
- Keep Assignment #3's feature extractors in the comparison (stored numbers may be reused without rerunning).
- Add **at least two** DL face recognition models:
  1. **InsightFace**'s recognition model (default, example on Eučilnica).
  2. **At least one additional** face-pretrained recognition model chosen by the student (e.g., FaceNet/InceptionResnetV1 pretrained on VGGFace2 or CASIA-WebFace, AdaFace, ArcFace variants).
- **HARD CONSTRAINT — Weights:** Do NOT use generic ImageNet weights (e.g., standard `torchvision` models with `pretrained=True`). Models must use weights trained specifically for **face recognition**.
- **HARD CONSTRAINT — Embeddings:** Extract the **feature embedding vector** (penultimate layer / embedding output), NOT final classification logits.

### Required Experiments
1. **(I) Detection only:** Report IoU metrics for VJ and all DL detectors.
2. **(II) Whole-image recognition:** Compute CMC curves, Rank-1, and Rank-5 accuracies on uncropped whole images for all feature extractors.
3. **(III) Full pipeline:** Run **only the best-performing detector** from (I), pass the detected faces to each feature extractor, and report CMC curves, Rank-1, and Rank-5 accuracies.

## 3. Common Biometrics Pitfalls to Check
Before finalizing or debugging code, verify:
- **Missed detections in Experiment III:** If a detector finds 0 faces in a probe image, count it as a recognition miss. Never drop missed images from the evaluation denominator (doing so artificially inflates Rank-1/Rank-5).
- **Multiple detections per image:** Define and document a deterministic selection rule (e.g., highest confidence score or largest bounding box).
- **Color space & preprocessing:** Verify BGR (OpenCV) vs. RGB (PyTorch/PIL) and match each model's expected input size, normalization range, and alignment (e.g., 112×112 aligned crops for InsightFace/ArcFace vs. 160×160 for FaceNet).
- **Similarity metric:** L2-normalize embeddings when using cosine similarity or Euclidean distance, and ensure gallery/probe indexing does not match an image against itself.
- **No hardcoded paths:** Keep dataset and weight paths configurable via arguments or constants at the top of the script.

## 4. Report Assistance Rules (LaTeX / PDF)
If the student asks for help with the report:
- Enforce the strict **2-page limit** (IEEEtran conference format).
- **Omit** Abstract, Introduction, and Related Work.
- Ensure all required visuals and tables are present: IoU table, CMC curves, and Rank-1 / Rank-5 tables for both Experiment (II) and (III).
- Help with LaTeX formatting, figure readability, and clarity—do not write unverified conclusions or pad text with filler.

## 5. Submission Checklist
Before submitting on Eučilnica, verify:
- [ ] All scripts run cleanly and reproduce the reported numbers.
- [ ] Only scripts and the 2-page PDF report are packaged (no dataset files or large model weights).
- [ ] The student can walk through and explain every model, preprocessing step, and metric in their code for the oral defense.