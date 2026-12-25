
import numpy as np
import pandas as pd
import pickle
import tensorflow as tf

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, LSTM, Dense,
    Add, Dropout, RepeatVector
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# 1. Load dataset
print("Loading captions and image features...")

df = pd.read_csv("dataset/cleaned_captions.csv")
features = np.load("image_features.npy", allow_pickle=True).item()

df = df[df["image"].isin(features.keys())].reset_index(drop=True)

print("Images:", len(features))
print("Captions:", len(df))

# 2. Create tokenizer
tokenizer = Tokenizer()
tokenizer.fit_on_texts(df["caption"])

vocab_size = len(tokenizer.word_index) + 1

sequences = tokenizer.texts_to_sequences(df["caption"])
max_length = max(len(seq) for seq in sequences) - 1

print("Vocabulary size:", vocab_size)
print("Maximum input length:", max_length)

# 3. Prepare one training sample per caption
X_image = np.zeros((len(df), 1280), dtype=np.float32)
X_text = np.zeros((len(df), max_length), dtype=np.int32)
y = np.zeros((len(df), max_length), dtype=np.int32)

for i, (image_name, sequence) in enumerate(
    zip(df["image"], sequences)
):
    X_image[i] = features[image_name]

    input_seq = sequence[:-1]
    target_seq = sequence[1:]

    X_text[i] = pad_sequences(
        [input_seq],
        maxlen=max_length,
        padding="pre",
        truncating="pre"
    )[0]

    y[i] = pad_sequences(
        [target_seq],
        maxlen=max_length,
        padding="pre",
        truncating="pre"
    )[0]

    if (i + 1) % 5000 == 0:
        print(f"Prepared {i + 1}/{len(df)} captions")

sample_weights = (y != 0).astype(np.float32)

print("Training samples:", len(y))

# 4. Build image branch
image_input = Input(shape=(1280,), name="image_input")

image_features = Dense(128, activation="relu")(image_input)
image_features = RepeatVector(max_length)(image_features)

# 5. Build text branch
text_input = Input(shape=(max_length,), name="text_input")

text_features = Embedding(
    vocab_size, 128, mask_zero=True
)(text_input)

# 6. Combine image and text
combined = Add()([image_features, text_features])

combined = LSTM(128, return_sequences=True)(combined)
combined = Dropout(0.3)(combined)

output = Dense(vocab_size, activation="softmax")(combined)

model = Model(
    inputs=[image_input, text_input],
    outputs=output
)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy"
)

model.summary()

# 7. Save best model
callbacks = [
    ModelCheckpoint(
        "caption_model.keras",
        save_best_only=True,
        monitor="val_loss"
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )
]

# 8. Train
print("\nStarting improved training...")

model.fit(
    [X_image, X_text],
    y,
    sample_weight=sample_weights,
    epochs=15,
    batch_size=16,
    validation_split=0.1,
    shuffle=True,
    callbacks=callbacks
)

# 9. Save final model and tokenizer
model.save("caption_model.keras")

with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

with open("max_length.txt", "w") as f:
    f.write(str(max_length))

print("\nImproved training completed!")
print("Model, tokenizer and max length saved.")

