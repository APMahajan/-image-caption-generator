
import os
import re
import pickle
import random
import shutil
import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model
model = tf.keras.models.load_model("caption_model.keras")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open("max_length.txt") as f:
    max_length = int(f.read())

cnn = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)

# Load original captions
df = pd.read_csv("dataset/captions.txt")

def generate_caption(image_path):
    image = Image.open(image_path).convert("RGB").resize((224, 224))
    arr = img_to_array(image)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)

    feature = cnn.predict(arr, verbose=0)
    caption = ["startseq"]

    for _ in range(max_length):
        seq = tokenizer.texts_to_sequences(
            [" ".join(caption)]
        )[0]

        seq = pad_sequences(
            [seq], maxlen=max_length, padding="pre"
        )

        pred = model.predict([feature, seq], verbose=0)
        probs = pred[0, -1, :].copy()
        probs[0] = 0

        start = tokenizer.word_index.get("startseq")
        if start:
            probs[start] = 0

        word = tokenizer.index_word.get(int(np.argmax(probs)))

        if not word or word == "endseq":
            break

        caption.append(word)

    return " ".join(caption[1:])

def clean_words(text):
    return set(re.findall(r"[a-z]+", str(text).lower())) - {
        "a", "an", "the", "is", "are", "in", "on",
        "at", "of", "and", "with", "to", "for"
    }

# Test 100 random dataset images
image_names = df["image"].drop_duplicates().tolist()
random.seed(42)
samples = random.sample(image_names, min(100, len(image_names)))

results = []

os.makedirs("demo_images", exist_ok=True)

for i, name in enumerate(samples, 1):
    path = os.path.join("dataset", "Images", name)

    if not os.path.exists(path):
        continue

    try:
        prediction = generate_caption(path)
        pred_words = clean_words(prediction)

        references = df[df["image"] == name]["caption"].tolist()

        best_score = 0
        best_reference = ""

        for ref in references:
            ref_words = clean_words(ref)
            union = pred_words | ref_words
            score = len(pred_words & ref_words) / len(union) if union else 0

            if score > best_score:
                best_score = score
                best_reference = ref

        results.append({
            "image": name,
            "prediction": prediction,
            "reference": best_reference,
            "score": best_score
        })

        print(f"{i}/{len(samples)}: {name} -> {prediction} | score={best_score:.2f}")

    except Exception as e:
        print("Skipped:", name, e)

# Select best matching examples
results.sort(key=lambda x: x["score"], reverse=True)
selected = [r for r in results if r["score"] >= 0.35][:10]

for i, item in enumerate(selected, 1):
    source = os.path.join("dataset", "Images", item["image"])
    destination = os.path.join("demo_images", f"demo_{i}.jpg")
    shutil.copy2(source, destination)

pd.DataFrame(selected).to_csv("demo_images/demo_captions.csv", index=False)

print("\nBEST DEMO IMAGES:")
for item in selected:
    print("Prediction:", item["prediction"])
    print("Reference:", item["reference"])
    print("Score:", round(item["score"], 2))
    print("---")

print(f"\nSaved {len(selected)} images in demo_images folder.")
