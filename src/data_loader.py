from pathlib import Path
import pandas as pd
from datasets import load_dataset

EMOTION_LABELS = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}


def convert_to_dataframe(dataset_split) -> pd.DataFrame:
    """Convert a Hugging Face dataset split to a DataFrame with an emotion name column."""
    df = dataset_split.to_pandas()
    df["emotion"] = df["label"].map(EMOTION_LABELS)
    return df


def load_emotion_dataset(dataset_name: str = "dair-ai/emotion", config: str = "split"):
    """Load train, validation, and test splits as DataFrames."""
    ds = load_dataset(dataset_name, config)
    train_df = convert_to_dataframe(ds["train"])
    val_df = convert_to_dataframe(ds["validation"])
    test_df = convert_to_dataframe(ds["test"])
    return train_df, val_df, test_df


def save_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, folder: str | Path):
    """Save train, validation, and test DataFrames as CSV files."""
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(path / "train.csv", index=False)
    val_df.to_csv(path / "validation.csv", index=False)
    test_df.to_csv(path / "test.csv", index=False)


def load_splits(folder: str | Path):
    """Load saved train, validation, and test CSV files."""
    path = Path(folder)
    train_df = pd.read_csv(path / "train.csv")
    val_df = pd.read_csv(path / "validation.csv")
    test_df = pd.read_csv(path / "test.csv")
    return train_df, val_df, test_df
