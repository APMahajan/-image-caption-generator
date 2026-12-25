
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array

IMAGE_FOLDER = "dataset/Images"

df = pd.read_csv("dataset/cleaned_captions.csv")
image_names = df["image"].unique()

print("Total unique images:", len(image_names))

# Load pretrained CNN
cnn = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)

features = {}
batch_size = 32

for start in range(0, len(image_names), batch_size):

    batch_names = image_names[start:start + batch_size]
    batch_images = []

    valid_names = []

    for name in batch_names:
        path = os.path.join(IMAGE_FOLDER, name)

        try:
            img = load_img(path, target_size=(224, 224))
            img = img_to_array(img)
            batch_images.append(img)
            valid_names.append(name)

        except Exception as e:
            print("Skipped:", name, e)

    if not batch_images:
        continue

    batch_images = np.array(batch_images, dtype=np.float32)
    batch_images = preprocess_input(batch_images)

    batch_features = cnn.predict(batch_images, verbose=0)

    for name, feature in zip(valid_names, batch_features):
        features[name] = feature

    print(f"Processed {len(features)}/{len(image_names)}")

np.save("image_features.npy", features)

print("\nFeature extraction completed!")
print("Total features:", len(features))


