import re
import pandas as pd


def to_lowercase(text: str) -> str:
    """Step 1: Convert text to lowercase."""
    return text.lower()


def remove_urls_and_mentions(text: str) -> str:
    """Step 2: Remove URLs and @mentions."""
    return re.sub(r"https?://\S+|www\.\S+|@\w+", "", text)


def remove_punctuation_and_digits(text: str) -> str:
    """Step 3: Remove punctuation and digits."""
    return re.sub(r"[^a-z\s]", "", text)


def remove_extra_spaces(text: str) -> str:
    """Step 4: Remove extra whitespace."""
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text: str) -> str:
    """Apply all text cleaning rules in the required order."""
    if not isinstance(text, str):
        return ""
    text = to_lowercase(text)
    text = remove_urls_and_mentions(text)
    text = remove_punctuation_and_digits(text)
    text = remove_extra_spaces(text)
    return text


def check_labels(df: pd.DataFrame) -> bool:
    """Verify that all labels are integers between 0 and 5."""
    valid = df["label"].between(0, 5).all()
    if not valid:
        invalid_values = df.loc[~df["label"].between(0, 5), "label"].unique()
        raise ValueError(f"Invalid labels found outside [0, 5]: {invalid_values}")
    return True


def clean_dataframe(df: pd.DataFrame, name: str = "dataset") -> pd.DataFrame:
    """Remove missing values, empty texts, duplicates, and conflicting labels, then clean text."""
    df = df.copy()
    initial_count = len(df)

    # 1. Missing values
    before = len(df)
    df = df.dropna(subset=["text", "label"])
    removed_missing = before - len(df)

    # 2. Empty or whitespace-only texts
    before = len(df)
    df = df[df["text"].astype(str).str.strip() != ""]
    removed_empty = before - len(df)

    # 3. Conflicting labels (same text assigned to more than one label)
    before = len(df)
    label_counts = df.groupby("text")["label"].nunique()
    conflicting_texts = label_counts[label_counts > 1].index
    df = df[~df["text"].isin(conflicting_texts)]
    removed_conflicts = before - len(df)

    # 4. Exact duplicates (same text and same label)
    before = len(df)
    df = df.drop_duplicates(subset=["text", "label"])
    removed_duplicates = before - len(df)

    # 5. Validate label range (0 to 5)
    check_labels(df)

    # 6. Apply text cleaning rules
    df["clean_text"] = df["text"].apply(clean_text)

    # Drop any text that became empty after cleaning
    before = len(df)
    df = df[df["clean_text"] != ""].reset_index(drop=True)
    removed_after_clean = before - len(df)

    total_removed = initial_count - len(df)
    print(f"--- {name} ---")
    print(f"Initial rows          : {initial_count}")
    print(f"Removed missing       : {removed_missing}")
    print(f"Removed empty texts   : {removed_empty}")
    print(f"Removed label conflict: {removed_conflicts}")
    print(f"Removed duplicates    : {removed_duplicates}")
    print(f"Removed post-cleaning : {removed_after_clean}")
    print(f"Total removed         : {total_removed}")
    print(f"Remaining rows        : {len(df)}\n")

    return df


def compare_before_after(df: pd.DataFrame, n: int = 3) -> None:
    """Print n sample messages before and after cleaning (preferring modified ones)."""
    changed = df[df["text"] != df["clean_text"]]
    samples = changed.head(n) if len(changed) >= n else df.head(n)

    for idx, (_, row) in enumerate(samples.iterrows(), start=1):
        print(f"Example {idx} ({row['emotion']}):")
        print(f"  Before: {row['text']}")
        print(f"  After : {row['clean_text']}\n")
