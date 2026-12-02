import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from sklearn.utils import compute_class_weight


def build_tokenizer(train_texts, vocab_size=10000, oov_token="<OOV>"):
    tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_token)
    tokenizer.fit_on_texts(train_texts)
    return tokenizer


def transform_text_to_padded_sequences(texts, tokenizer, max_len=50, padding='pre', truncating='pre'):
    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(sequences, maxlen=max_len, padding=padding, truncating=truncating)


def compute_class_weights(y_train):
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def encode_labels_one_hot(y_train, y_val, y_test, num_classes=6):
    y_train_oh = to_categorical(y_train, num_classes=num_classes)
    y_val_oh = to_categorical(y_val, num_classes=num_classes)
    y_test_oh = to_categorical(y_test, num_classes=num_classes)
    return y_train_oh, y_val_oh, y_test_oh


def run_full_preprocessing(train_df, val_df, test_df, vocab_size=10000, max_len=50,
                           num_classes=6, text_col='clean_text', label_col='label',
                           padding='pre', truncating='pre'):
    tokenizer = build_tokenizer(train_df[text_col], vocab_size=vocab_size)

    X_train = transform_text_to_padded_sequences(train_df[text_col], tokenizer, max_len, padding, truncating)
    X_val = transform_text_to_padded_sequences(val_df[text_col], tokenizer, max_len, padding, truncating)
    X_test = transform_text_to_padded_sequences(test_df[text_col], tokenizer, max_len, padding, truncating)

    y_train_oh, y_val_oh, y_test_oh = encode_labels_one_hot(
        train_df[label_col], val_df[label_col], test_df[label_col], num_classes=num_classes
    )

    class_weights = compute_class_weights(train_df[label_col])

    return {
        'tokenizer': tokenizer,
        'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
        'y_train_oh': y_train_oh, 'y_val_oh': y_val_oh, 'y_test_oh': y_test_oh,
        'class_weights': class_weights
    }