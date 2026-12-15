# FitWay: Visual Outfit Compatibility Prediction (Polyvore FITB)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktnguyenx/fitway-polyvore-fitb/blob/main/FitWay_Final_Notebook.ipynb)

**Team Members:** Lorraine, Sita, Linh, Rahee, Tiffany

Visual outfit compatibility modeling on the four-choice Polyvore Outfits Fill-in-the-Blank (FITB) benchmark (disjoint split) using frozen visual encoders (ResNet-18 and CLIP ViT-B/32), train-only feature standardization, and a shared MLP compatibility scorer.

## Key Results (Final)
Evaluated on the held-out test split ($N = 15,145$ FITB questions; 4-choice chance $= 25.00\%$):

| Model | Test Loss (CE) | Test Accuracy | vs. Random |
| :--- | :---: | :---: | :---: |
| Uniform Random Baseline | 1.3863 | 25.06% | — |
| Unstandardized ResNet-18 + MLP (M1) | 1.3870 | 25.88% | +0.82 pts |
| Standardized ResNet-18 + MLP, 3 Seeds (M2) | 1.2369 | 43.39% ± 0.17% | +18.33 pts |
| **Standardized CLIP ViT-B/32 + MLP (Final)** | **1.0072** | **57.28%** | **+32.22 pts** |

The ± value for the 3-seed ResNet-18 model is the standard deviation across seeds. The 95% confidence interval for its test accuracy is ± 0.79 pts. The unstandardized ResNet-18 result (M1) comes from Milestone 1 and is not rerun in the final notebook.

![Polyvore FITB Test Accuracy](figures/slide5_results_final.png)

* **Full-Data CLIP Generalization:** Validation accuracy peaked at **57.57%** (Epoch 2, $N = 3,000$) and held-out test accuracy reached **57.28%** (a 0.29-pt gap), confirming clean generalization.
* **Sanity & Leakage Checks (E1–E5):** Initial loss `1.3968` ($\approx \ln 4$), 32-sample overfit reached `100.0%` accuracy (`0.0002` loss), and shuffled-label control collapsed to `23.43%` validation accuracy.
* **Data-Size Scaling (E6):** Validation accuracy improved by **+17.43 pts** from 10% (`27.47%`) to 100% (`44.90%`) of the training set without plateauing.
* **Controlled Pilot Experiments (E8):** Tested CLIP ViT-B/32 (+11.0 pts), unfrozen ResNet-18 `layer4` (+4.0 pts), and a BatchNorm + Dropout MLP head (+1.0 pt) on matched pilot subsets, motivating our full-dataset CLIP upgrade.
* **Error Analysis (E9, ResNet-18 model):** Balanced per-class precision/recall/F1 (0.43–0.44 across all four candidate slots), with remaining errors driven by visually similar distractors, subjective ground truth, and mean-pooling over outfit items.

## Repository Structure
```text
fitway-polyvore-fitb/
├── FitWay_Final_Notebook.ipynb    # Consolidated, reproducible Colab notebook (ResNet-18 + CLIP)
├── FitWay_Slides.pdf              # Final presentation deck
├── figures/
│   ├── slide5_results_final.png   # Held-out test accuracy comparison (Final)
│   ├── slide6_failure_case.png    # Representative CLIP test failure case
│   ├── loss_curves.png            # ResNet-18 full-data training vs. validation loss & accuracy (E4)
│   ├── learning_curve.png         # ResNet-18 data-size scaling curve (E6)
│   └── confusion_matrix.png       # ResNet-18 held-out test confusion matrix (E9)
└── README.md
```

---

## Reproducibility

1. Click **Open in Colab** above (T4 GPU runtime recommended for initial embedding extraction).
2. Provide an approved Hugging Face read token when prompted (`mvasil/polyvore-outfits`, pinned revision `22cc0c748c293a598e1df561a76abe96273cb76a`).
3. Run top-to-bottom via **Runtime → Restart and run all** (`SEED = 42`). Extracted embeddings and Hugging Face Parquet files cache automatically to Google Drive (`/content/drive/MyDrive/FitWay_M2`).
