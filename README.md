# FitWay: Visual Outfit Compatibility Prediction (Polyvore FITB)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktnguyenx/fitway-polyvore-fitb/blob/main/FitWay_Milestone2_Notebook.ipynb)

**Team Members:** Lorraine, Sita, Linh, Rahee, Tiffany

Visual outfit compatibility modeling on the four-choice **Polyvore Outfits Fill-in-the-Blank (FITB)** benchmark (`disjoint` split) using frozen ImageNet ResNet-18 embeddings and a shared MLP compatibility scorer.

---

## Key Results (Milestone 2)

Evaluated on the held-out test split ($N = 15,145$ FITB questions; 4-choice chance = 25.00%):

| Model | Test Loss (CE) | Test Accuracy (Mean ± 95% CI) | Δ vs. Random |
| :--- | :---: | :---: | :---: |
| Uniform Random Baseline | 1.3863 | 25.06% | — |
| Milestone 1 Baseline (Unstandardized ResNet-18 + MLP) | 1.3870 | 25.88% | +0.82 pts |
| **Milestone 2 Baseline (Standardized ResNet-18 + MLP, 3 Seeds)** | **1.2369** | **43.39% ± 0.79%** | **+18.33 pts** |

* **Validation Peak (E4):** **44.90%** validation accuracy ($N = 3,000$) at Epoch 2 after adding train-only feature standardization.
* **Sanity & Leakage Checks (E1–E5):** Initial loss `1.3974` ($\approx \ln 4$), 32-sample overfit reached `100.0%` accuracy (`0.0002` loss), and shuffled-label control collapsed to `23.43%` validation accuracy.
* **Data-Size Scaling (E6):** Validation accuracy improved by **+17.43 percentage points** from 10% (`27.47%`) to 100% (`44.90%`) of the training set without plateauing.
* **Controlled Experiments (E8):** Tested CLIP ViT-B/32 embeddings (+11.0 pts, lowest val loss `1.3351`), unfrozen ResNet-18 `layer4` (+4.0 pts), and a BatchNorm + Dropout MLP head (+1.0 pt) on matched pilot subsets. CLIP is the top priority for full-dataset scaling in the final milestone.
* **Error Analysis (E9):** Balanced per-class precision/recall/F1 (`0.43–0.44` across all four candidate slots), with high-confidence misclassifications (`81.9%–89.5%`) driven by visually similar distractors.

---

## Repository Structure

```text
fitway-polyvore-fitb/
├── FitWay_Milestone2_Notebook.ipynb   # Consolidated, reproducible Colab notebook (E1–E9)
├── FitWay_Milestone2_Report.pdf       # Milestone 2 technical report
├── figures/
│   ├── loss_curves.png                # Full-data training vs. validation loss & accuracy (E4)
│   ├── learning_curve.png             # Data-size scaling curve (E6)
│   └── confusion_matrix.png           # Held-out test confusion matrix (E9)
└── README.md
```

---

## Reproducibility

1. Click **Open in Colab** above (T4 GPU runtime recommended for initial embedding extraction).
2. Provide an approved Hugging Face read token when prompted (`mvasil/polyvore-outfits`, pinned revision `22cc0c748c293a598e1df561a76abe96273cb76a`).
3. Run top-to-bottom via **Runtime → Restart and run all** (`SEED = 42`). Extracted embeddings and Hugging Face Parquet files cache automatically to Google Drive (`/content/drive/MyDrive/FitWay_M2`).
