from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_learning_curves(history, model_name, save_path: str | Path | None = None):
    """Plot training and validation loss and accuracy curves."""
    hist = history.history if hasattr(history, "history") else history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss Plot
    ax1.plot(hist['loss'], label='Train Loss', color='blue', linewidth=2)
    ax1.plot(hist['val_loss'], label='Validation Loss', color='orange', linewidth=2)
    ax1.set_title(f'{model_name} - Loss Curve')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Categorical Crossentropy')
    ax1.legend()
    ax1.grid(True)

    # Accuracy Plot
    ax2.plot(hist['accuracy'], label='Train Accuracy', color='blue', linewidth=2)
    ax2.plot(hist['val_accuracy'], label='Validation Accuracy', color='orange', linewidth=2)
    ax2.set_title(f'{model_name} - Accuracy Curve')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=150)
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names, title: str,
                          save_path: str | Path | None = None):
    """Plot and optionally save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=150)
    plt.show()


def plot_model_comparison(comparison_df, save_path: str | Path | None = None):
    """Plot grouped bar chart of Test Accuracy and Test Macro F1 across models."""
    models = comparison_df["Model"].tolist()
    acc = comparison_df["Test Accuracy"].tolist()
    macro_f1 = comparison_df["Test Macro F1"].tolist()

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width / 2, acc, width, label="Test Accuracy", color="#4C72B0")
    bars2 = ax.bar(x + width / 2, macro_f1, width, label="Test Macro F1", color="#DD8452")

    ax.set_ylabel("Score")
    ax.set_title("Model Comparison on Test Set (Accuracy vs Macro F1)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=150)
    plt.show()


def plot_per_class_f1(per_class_df, save_path: str | Path | None = None):
    """Plot grouped bar chart of per-class F1 scores for all models."""
    ax = per_class_df.plot(kind="bar", figsize=(11, 5), width=0.75)
    ax.set_title("Per-Class Test F1 Score Comparison")
    ax.set_xlabel("Emotion")
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 1.08)
    ax.legend(title="Model")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=0)
    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=150)
    plt.show()


def plot_side_by_side_confusion_matrices(
    cms_by_model: dict[str, np.ndarray],
    class_names: list[str],
    save_path: str | Path | None = None,
):
    """Plot multiple confusion matrices side by side for direct comparison."""
    n = len(cms_by_model)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, cm) in zip(axes, cms_by_model.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            cbar=False,
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.suptitle("Test Set Confusion Matrices Across Models", fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.show()