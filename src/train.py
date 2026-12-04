from pathlib import Path
import time
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from src.models import BATCH_SIZE, EPOCHS


def train_and_time_model(model, model_name, X_train, y_train_oh, X_val, y_val_oh,
                         class_weights, epochs=EPOCHS, batch_size=BATCH_SIZE,
                         models_dir: str | Path = "models", patience: int = 3):
    """
    Trains a model with EarlyStopping, ModelCheckpoint, class weights, and execution timing.
    """
    save_dir = Path(models_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    filepath = save_dir / f"best_{model_name.lower()}_model.keras"

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            filepath=str(filepath),
            monitor='val_loss',
            save_best_only=True
        )
    ]

    start_time = time.time()

    history = model.fit(
        X_train, y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,  # Handles class imbalance
        callbacks=callbacks,
        verbose=1
    )

    elapsed_time = time.time() - start_time
    print(f"\n[{model_name}] Training Completed in {elapsed_time:.2f} seconds.")
    print(f"[{model_name}] Best checkpoint saved to: {filepath}")

    return history, elapsed_time