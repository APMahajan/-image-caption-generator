
import csv
import re
import string

caption_file = "dataset/captions.txt"

# Store captions for each image
descriptions = {}

# Read CSV file
with open(caption_file, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        image = row["image"]
        caption = row["caption"]

        # Convert to lowercase
        caption = caption.lower()

        # Replace hyphens with spaces
        caption = caption.replace("-", " ")

        # Remove punctuation
        caption = caption.translate(
            str.maketrans("", "", string.punctuation)
        )

        # Remove words containing numbers
        words = caption.split()
        words = [word for word in words if word.isalpha()]

        # Rebuild caption
        caption = " ".join(words)

        # Add start and end tokens
        caption = "startseq " + caption + " endseq"

        descriptions.setdefault(image, []).append(caption)

# Build vocabulary
vocabulary = set()

for captions in descriptions.values():
    for caption in captions:
        vocabulary.update(caption.split())

# Save cleaned captions
with open("descriptions.txt", "w", encoding="utf-8") as file:
    for image, captions in descriptions.items():
        for caption in captions:
            file.write(image + "\t" + caption + "\n")

print("Total images with captions:", len(descriptions))
print("Total captions:", sum(len(c) for c in descriptions.values()))
print("Vocabulary size:", len(vocabulary))

print("\nSample cleaned captions:")
for caption in descriptions[list(descriptions.keys())[0]]:
    print(caption)
