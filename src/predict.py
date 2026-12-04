import argparse
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from src.cleaning import clean_text
from src.data_loader import EMOTION_LABELS
from src.models import MAX_LEN
from src.preprocessing import transform_text_to_padded_sequences


class EmotionPredictor:
    """End-to-end text emotion predictor wrapping a saved Keras model and tokenizer."""

    def __init__(
        self,
        model_path: str | Path = "models/best_lstm_model.keras",
        tokenizer_path: str | Path = "models/tokenizer.pkl",
        max_len: int = MAX_LEN,
        padding: str = "pre",
        truncating: str = "pre",
    ):
        self.model_path = Path(model_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.max_len = max_len
        self.padding = padding
        self.truncating = truncating

        self.model = tf.keras.models.load_model(self.model_path)
        with open(self.tokenizer_path, "rb") as f:
            self.tokenizer = pickle.load(f)

    def predict(self, texts: str | list[str]) -> dict[str, Any] | list[dict[str, Any]]:
        """Predict emotion label, confidence, and full probability distribution for text(s)."""
        single_input = isinstance(texts, str)
        raw_texts = [texts] if single_input else list(texts)
        cleaned_texts = [clean_text(t) for t in raw_texts]

        sequences = transform_text_to_padded_sequences(
            cleaned_texts,
            self.tokenizer,
            max_len=self.max_len,
            padding=self.padding,
            truncating=self.truncating,
        )
        probs_batch = self.model.predict(sequences, verbose=0)

        results = []
        for raw, cleaned, probs in zip(raw_texts, cleaned_texts, probs_batch):
            pred_idx = int(np.argmax(probs))
            results.append(
                {
                    "text": raw,
                    "clean_text": cleaned,
                    "label_id": pred_idx,
                    "emotion": EMOTION_LABELS[pred_idx],
                    "confidence": float(probs[pred_idx]),
                    "probabilities": {
                        EMOTION_LABELS[i]: float(probs[i])
                        for i in range(len(EMOTION_LABELS))
                    },
                }
            )

        return results[0] if single_input else results


def predict_emotion(
    texts: str | list[str],
    model_path: str | Path = "models/best_lstm_model.keras",
    tokenizer_path: str | Path = "models/tokenizer.pkl",
    max_len: int = MAX_LEN,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Convenience wrapper to load artifacts and run emotion prediction."""
    predictor = EmotionPredictor(
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        max_len=max_len,
    )
    return predictor.predict(texts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict emotion from input text.")
    parser.add_argument("text", type=str, help="Input sentence to classify.")
    parser.add_argument(
        "--model",
        type=str,
        default="models/best_lstm_model.keras",
        help="Path to trained Keras model.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="models/tokenizer.pkl",
        help="Path to pickled Keras Tokenizer.",
    )
    args = parser.parse_args()

    result = predict_emotion(args.text, model_path=args.model, tokenizer_path=args.tokenizer)
    print(f"Text       : {result['text']}")
    print(f"Cleaned    : {result['clean_text']}")
    print(f"Prediction : {result['emotion']} ({result['confidence']:.2%})")
    print("Probabilities:")
    for emotion, prob in sorted(result["probabilities"].items(), key=lambda x: x[1], reverse=True):
        print(f"  {emotion:<10s}: {prob:.4f}")
