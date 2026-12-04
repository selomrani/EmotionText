import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, SimpleRNN, LSTM, Dense, Dropout

VOCAB_SIZE = 10000      # Top 10,000 words from Train split
EMBEDDING_DIM = 64      # Embedding vector dimension
MAX_LEN = 50            # Padded sequence length
UNITS = 64              # Number of recurrent units
NUM_CLASSES = 6         # 6 target emotions (sadness, joy, love, anger, fear, surprise)
LEARNING_RATE = 0.001   # Adam optimizer default rate
BATCH_SIZE = 32
EPOCHS = 15


def build_recurrent_model(model_type='lstm',
                          vocab_size=VOCAB_SIZE,
                          embedding_dim=EMBEDDING_DIM,
                          max_len=MAX_LEN,
                          units=UNITS,
                          num_classes=NUM_CLASSES,
                          lr=LEARNING_RATE):
    model = Sequential(name=f"Emotion_{model_type.upper()}_Model")

    # 1. Input & Embedding Layer
    model.add(Input(shape=(max_len,)))
    model.add(Embedding(input_dim=vocab_size,
                        output_dim=embedding_dim))

    # 2. Recurrent Layer (SimpleRNN or LSTM)
    if model_type.lower() == 'rnn':
        model.add(SimpleRNN(units, return_sequences=False))
    elif model_type.lower() == 'lstm':
        model.add(LSTM(units, return_sequences=False))
    else:
        raise ValueError("model_type must be 'rnn' or 'lstm'")

    # 3. Regularization & Output Layer
    model.add(Dropout(0.3))
    model.add(Dense(num_classes, activation='softmax'))

    # 4. Compile Model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

