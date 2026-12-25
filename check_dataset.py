
import os

# Dataset paths
image_folder = "dataset/Images"
caption_file = "dataset/captions.txt"

# Count images
images = os.listdir(image_folder)
print("Total images:", len(images))

# Check captions file
print("\nCaptions file exists:", os.path.exists(caption_file))

# Read first 5 caption lines
print("\nFirst 5 caption lines:")
with open(caption_file, "r", encoding="utf-8") as file:
    for i in range(5):
        print(file.readline().strip())
