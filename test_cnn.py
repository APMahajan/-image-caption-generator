
import numpy as np
from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.applications.mobilenet_v2 import decode_predictions
from tensorflow.keras.preprocessing.image import img_to_array

model = MobileNetV2(weights="imagenet")

image = Image.open("test_car.jpg").convert("RGB")
image = image.resize((224, 224))

image = img_to_array(image)
image = np.expand_dims(image, axis=0)
image = preprocess_input(image)

prediction = model.predict(image, verbose=0)

results = decode_predictions(prediction, top=5)[0]

print("\nCNN predictions:")

for _, label, score in results:
    print(f"{label}: {score:.2%}")
