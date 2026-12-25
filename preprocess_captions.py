
import pandas as pd
import string

# Load captions dataset
df = pd.read_csv("dataset/captions.txt")

print("Original captions:", len(df))

# Clean captions
def clean_caption(caption):
    caption = caption.lower()
    caption = caption.translate(
        str.maketrans("", "", string.punctuation)
    )

    words = caption.split()
    words = [word for word in words if word.isalpha()]

    caption = " ".join(words)

    return "startseq " + caption + " endseq"


df["caption"] = df["caption"].apply(clean_caption)

# Save cleaned captions
df.to_csv("dataset/cleaned_captions.csv", index=False)

print("\nCleaning completed!")
print("Total captions:", len(df))

print("\nFirst 5 cleaned captions:")
print(df.head())
