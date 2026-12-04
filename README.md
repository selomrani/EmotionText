# EmotionText

6-class NLP emotion classification (`sadness`, `joy`, `love`, `anger`, `fear`, `surprise`) on the [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion) dataset, comparing a **TF-IDF + Logistic Regression** baseline against **SimpleRNN** and **LSTM** recurrent neural networks.

## Results (Test Set, `n = 2,000`)

| Model | Test Accuracy | Test Macro-F1 | Test Weighted-F1 | Errors / 2,000 |
| :--- | ---: | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | 87.75% | 84.01% | 88.08% | 245 |
| SimpleRNN (`64` units) | 76.35% | 66.80% | 76.97% | 473 |
| **LSTM (`64` units)** | **90.05%** | **86.70%** | **90.25%** | **199** |

Full breakdown and error analysis: [`reports/summary.md`](reports/summary.md).

## Project Structure

```text
EmotionText/
├── config/config.yaml
├── data/
│   ├── raw/                     # Raw dataset CSV splits (gitignored)
│   └── processed/               # Cleaned CSV splits (gitignored)
├── models/                      # Saved .keras models, tokenizer.pkl, metrics JSON (gitignored)
├── notebooks/
│   ├── 01_data_loading_and_cleaning.ipynb
│   ├── 02_exploration.ipynb
│   ├── 03_text_preprocessing.ipynb
│   ├── 04_baseline_tfidf_logreg.ipynb
│   ├── 05_rnn_lstm.ipynb
│   └── 06_evaluation_comparison.ipynb
├── reports/
│   ├── figures/                 # Generated plots & confusion matrices (gitignored)
│   └── summary.md               # Experiment summary report
└── src/
    ├── data_loader.py           # Dataset download & split I/O
    ├── cleaning.py              # Text normalization & label validation
    ├── preprocessing.py         # Tokenization, padding, one-hot encoding, class weights
    ├── models.py                # SimpleRNN & LSTM model builders
    ├── train.py                 # Training loop with EarlyStopping, ModelCheckpoint & timing
    ├── evaluate.py              # Metrics, confusion pairs & model comparison helpers
    ├── visuals.py               # Learning curves, confusion matrices & comparison charts
    └── predict.py               # EmotionPredictor class & CLI for inference
```

## Quickstart

```bash
# Install dependencies (Python >= 3.11)
uv sync

# Run emotion prediction using the trained LSTM model
python -m src.predict "I am so excited and grateful for everything!"
```
