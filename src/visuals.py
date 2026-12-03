import matplotlib.pyplot as plt


def plot_learning_curves(history, model_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss Plot
    ax1.plot(history.history['loss'], label='Train Loss', color='blue', linewidth=2)
    ax1.plot(history.history['val_loss'], label='Validation Loss', color='orange', linewidth=2)
    ax1.set_title(f'{model_name} - Loss Curve')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Categorical Crossentropy')
    ax1.legend()
    ax1.grid(True)

    # Accuracy Plot
    ax2.plot(history.history['accuracy'], label='Train Accuracy', color='blue', linewidth=2)
    ax2.plot(history.history['val_accuracy'], label='Validation Accuracy', color='orange', linewidth=2)
    ax2.set_title(f'{model_name} - Accuracy Curve')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.show()