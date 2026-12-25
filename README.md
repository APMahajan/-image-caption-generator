# 🖼️ AI Image Caption Generator

**An end-to-end Deep Learning project that automatically generates natural-language descriptions for images using CNN and LSTM.**

\<p align="center">
&#x20; \<img src="assets/app-screenshot.webp" alt="AI Image Caption Generator application screenshot" width="850"/>
\</p>

\<p align="center">
&#x20; \<strong>Upload an image. Generate an AI-powered caption.\</strong>
\</p>

---

## 📌 Overview

AI Image Caption Generator is a Deep Learning application that understands the visual content of an image and generates a meaningful text description.

The project combines **MobileNetV2 (CNN)** for image feature extraction and **LSTM (RNN)** for sequence generation.

It uses the Flickr8k dataset to train the model and provides an interactive interface built with Streamlit.

## ✨ Features

- Upload images in JPG, JPEG, or PNG format.
- Extract image features using pretrained MobileNetV2.
- Generate captions using an LSTM-based model.
- Interactive Streamlit user interface.
- Display generated captions instantly.
- Copy generated captions.
- End-to-end image preprocessing and model training pipeline.

## 🧠 Model Architecture

The project uses an encoder-decoder architecture.

```text
             Input Image
                  |
                  v
              MobileNetV2
                  |
                  v
          Image Feature Vector
               (1280)
                  |
                  v
             Dense Layer
                  |
                  |
                  +------------------+
                                     |
Caption Text                         |
     |                               |
     v                               |
  Tokenization                       |
     |                               |
     v                               |
  Embedding Layer                    |
     |                               |
     +---------------+---------------+
                     |
                     v
                 LSTM Layer
                     |
                     v
              Dense + Softmax
                     |
                     v
             Generated Caption
```

### Technologies used in the model

| Component   | Description                           |
| ----------- | ------------------------------------- |
| MobileNetV2 | Image feature extraction              |
| Embedding   | Word representation                   |
| LSTM        | Caption sequence generation           |
| Dense       | Feature transformation and prediction |
| Softmax     | Next-word probability prediction      |

## 🛠️ Tech Stack

- **Language:** Python
- **Deep Learning:** TensorFlow / Keras
- **Computer Vision:** MobileNetV2
- **NLP:** Tokenization and sequence padding
- **Frontend:** Streamlit
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib

## 📂 Project Structure

```text
image-caption-generator/
│
├── app.py
├── train_model.py
├── extract_features.py
├── preprocess_captions.py
├── check_dataset.py
├── find_demo_images.py
│
├── dataset/
│   ├── Images/
│   ├── captions.txt
│   └── cleaned_captions.csv
│
├── assets/
│   └── app-screenshot.webp
│
├── caption_model.keras
├── tokenizer.pkl
├── max_length.txt
│
├── requirements.txt
├── README.md
└── .gitignore
```

*The dataset, generated feature files, and trained model artifacts may be stored separately depending on their size and GitHub upload availability.*

## 📊 Dataset

This project uses the **Flickr8k dataset**.

- Approximately 8,000 images.
- Five human-written captions per image.
- Approximately 40,000 captions.
- Used for image-caption training and evaluation.

The dataset is used to teach the model the relationship between visual features and natural-language descriptions.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/APMahajan/-image-caption-generator.git
```

### 2. Navigate to the project

```bash
cd -image-caption-generator
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Prepare the dataset

Download the Flickr8k dataset and arrange the files as follows:

```text
dataset/
├── Images/
└── captions.txt
```

### 6. Run preprocessing

```bash
python preprocess_captions.py
```

### 7. Extract image features

```bash
python extract_features.py
```

### 8. Train the model

```bash
python train_model.py
```

Training generates the model and tokenizer artifacts required for inference.

### 9. Run the application

Ensure the trained model artifacts are available, then execute:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## 📈 Training Details

| Parameter               | Value                           |
| ----------------------- | ------------------------------- |
| Dataset                 | Flickr8k                        |
| Image feature extractor | MobileNetV2                     |
| Feature dimensions      | 1280                            |
| Embedding dimensions    | 128                             |
| LSTM units              | 128                             |
| Dropout                 | 0.3                             |
| Optimizer               | Adam                            |
| Loss function           | Sparse Categorical Crossentropy |
| Maximum epochs          | 15                              |
| Training stopped        | 12 epochs (Early Stopping)      |

## ⚠️ Limitations

- The model is trained on Flickr8k, so its vocabulary and visual understanding are limited.
- It may generate inaccurate captions for unfamiliar objects or complex scenes.
- It does not have the broad visual understanding of modern vision-language models.
- Generated captions should be treated as predictions, not guaranteed facts.

## 🚀 Future Improvements

- Train on larger image-caption datasets.
- Experiment with attention mechanisms.
- Implement Transformer-based caption generation.
- Improve caption quality using beam search.
- Evaluate using BLEU, METEOR, and CIDEr.
- Deploy the application for public access.

## 🎯 Learning Outcomes

Through this project, I explored:

- CNN-based image feature extraction.
- NLP preprocessing and tokenization.
- Word embeddings and sequence padding.
- LSTM-based sequence generation.
- Combining Computer Vision and Natural Language Processing.
- Building and deploying a Deep Learning application using Streamlit.

## 👨‍💻 Author

**Atul Mahajan**

GitHub: [APMahajan](https://github.com/APMahajan)

Project Repository: [AI Image Caption Generator](https://github.com/APMahajan/-image-caption-generator)

---

\<p align="center">   ⭐ If you find this project useful, consider giving it a star! \</p>
