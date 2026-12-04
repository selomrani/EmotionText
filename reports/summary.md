# EmotionText — Experiment Summary Report

## 1. Dataset & Preprocessing

- **Source:** [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion) (`split` config), 6 classes: `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`.
- **Cleaning (`src/cleaning.py`):** Lowercasing, removing URLs & `@mentions`, stripping punctuation & digits, collapsing whitespace, and removing missing values, empty texts, exact duplicates, and conflicting labels.
  - **Train:** 16,000 → **15,939** (60 conflicting labels + 1 duplicate removed)
  - **Validation:** 2,000 → **1,996** (4 conflicting labels removed)
  - **Test:** 2,000 → **2,000** (0 removed)
- **Class Imbalance:** `joy` (~33%) and `sadness` (~29%) make up >60% of the training set, while `love` (~8%) and `surprise` (~3.6%) are heavily underrepresented. Balanced class weights (`sklearn.utils.compute_class_weight`) and **Macro-F1** were used to address this.
- **Sequence Settings:** `vocab_size = 10,000` (`<OOV>` token), `max_len = 50` (~95th percentile message length), pre-padding.

---

## 2. Model Comparison (Held-Out Test Set, `n = 2,000`)

| Model | Params | Train Time | Test Accuracy | Test Macro-F1 | Test Weighted-F1 | Misclassified |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **TF-IDF + Logistic Regression** | 60,006 | 13.97s | 87.75% | 84.01% | 88.08% | 245 / 2,000 |
| **SimpleRNN** *(Emb 64 + RNN 64 + Drop 0.3)* | 648,646 | 24.70s *(6 ep, RTX 3090)* | 76.35% | 66.80% | 76.97% | 473 / 2,000 |
| **LSTM** *(Emb 64 + LSTM 64 + Drop 0.3)* | 673,414 | 33.00s *(7 ep, RTX 3090)* | **90.05%** | **86.70%** | **90.25%** | **199 / 2,000** |

### Per-Class Test F1 Scores

| Emotion | Support | TF-IDF + LogReg | SimpleRNN | LSTM |
| :--- | ---: | ---: | ---: | ---: |
| `sadness` | 581 | 0.9114 | 0.8603 | **0.9455** |
| `joy` | 695 | 0.9015 | 0.8430 | **0.9116** |
| `love` | 159 | 0.7787 | 0.6199 | **0.8274** |
| `anger` | 275 | 0.8818 | 0.7318 | **0.8969** |
| `fear` | 224 | 0.8591 | 0.5757 | **0.8671** |
| `surprise` | 66 | 0.7081 | 0.3770 | **0.7532** |

---

## 3. Key Findings & Error Analysis

1. **LSTM is the clear winner:** Outperforms both SimpleRNN (+13.70% accuracy, +19.90% macro-F1) and TF-IDF + Logistic Regression (+2.30% accuracy, +2.69% macro-F1) across all six emotion classes. LSTM correctly classified **108 test examples** that TF-IDF + LogReg missed.
2. **SimpleRNN suffers from vanishing gradients & early overfitting:** Validation loss bottomed out at epoch 3 (`0.6784`) while training accuracy climbed to `96.8%`, severely hurting minority classes (`surprise` F1 = `0.3770`, `fear` F1 = `0.5757`).
3. **EDA confusion hypothesis confirmed:** Across every model, `joy → love` was the #1 confusion pair (59 for baseline, 96 for SimpleRNN, 51 for LSTM), followed by `sadness → anger` and `fear → surprise` (16 for LSTM, 17 for baseline).
4. **Hard / noisy examples:** **113 test messages** were misclassified by all three models, often due to ambiguous phrasing, negation (`"i don t feel particularly agitated"`), misspellings causing OOV tokens (`"wonderfull"`), or borderline ground-truth labels.

---

## 4. Saved Figures & Artifacts

- `reports/figures/simplernn_learning_curves.png` & `lstm_learning_curves.png`
- `reports/figures/simplernn_confusion_matrix.png` & `lstm_confusion_matrix.png`
- `reports/figures/model_comparison_metrics.png`
- `reports/figures/per_class_f1_comparison.png`
- `reports/figures/all_models_confusion_matrices.png`
- `models/best_lstm_model.keras`, `models/best_simplernn_model.keras`, `models/baseline_tfidf_logreg.pkl`, `models/tokenizer.pkl`, `models/recurrent_training_results.json`
