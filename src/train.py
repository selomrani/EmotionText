import time
import os
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

os.makedirs("models", exist_ok=True)


def train_and_time_model(model, model_name, X_train, y_train_oh, X_val, y_val_oh,
                         class_weights, epochs=EPOCHS, batch_size=BATCH_SIZE):
    """
    Trains a model with EarlyStopping, ModelCheckpoint, class weights, and execution timing.
    """
    filepath = f"models/best_{model_name.lower()}_model.keras"

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            filepath=filepath,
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

    return history, elapsed_time


# --- Train SimpleRNN ---
print(">>> Starting SimpleRNN Training...")
rnn_history, rnn_time = train_and_time_model(
    rnn_model, "SimpleRNN",
    X_train, y_train_oh,
    X_val, y_val_oh,
    class_weights
)

# --- Train LSTM ---
print("\n>>> Starting LSTM Training...")
lstm_history, lstm_time = train_and_time_model(
    lstm_model, "LSTM",
    X_train, y_train_oh,
    X_val, y_val_oh,
    class_weights
)