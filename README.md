
\# 🖼️ AI Image Caption Generator



\*\*An End-to-End Deep Learning Project using CNN (MobileNetV2) and LSTM\*\*



Generate natural-language descriptions from images using Deep Learning and Computer Vision.



<p align="center">

&#x20; <img src="assets/app-screenshot.webp" alt="ImageCaption AI Application" width="850"/>

</p>



\## 🚀 Project Overview



The AI Image Caption Generator is a Deep Learning application that automatically generates textual descriptions for uploaded images.



The project combines Computer Vision and Natural Language Processing (NLP) to understand image features and generate captions.



Users can upload an image through the Streamlit web interface and receive an AI-generated caption.



\## ✨ Features



\- Upload images in JPG, JPEG, and PNG formats.

\- Preview uploaded images.

\- Extract image features using MobileNetV2.

\- Generate captions using an LSTM network.

\- Interactive Streamlit user interface.

\- Pretrained CNN weights from ImageNet.



\## 🧠 Model Architecture



This project follows a CNN + LSTM encoder-decoder approach.



```text

&#x20;            Input Image

&#x20;                 |

&#x20;                 v

&#x20;         MobileNetV2 CNN

&#x20;         (Feature Extractor)

&#x20;                 |

&#x20;                 v

&#x20;         1280-Dimensional

&#x20;           Feature Vector

&#x20;                 |

&#x20;                 v

&#x20;         Image + Text Embedding

&#x20;                 |

&#x20;                 v

&#x20;             LSTM Layer

&#x20;                 |

&#x20;                 v

&#x20;        Word-by-Word Prediction

&#x20;                 |

&#x20;                 v

&#x20;          Generated Caption

```



\### 1. MobileNetV2 (CNN)



\- Uses pretrained ImageNet weights.

\- Removes the original classification head.

\- Extracts a 1280-dimensional image feature vector.

\- Input image size: 224 × 224 pixels.



\### 2. LSTM (Language Generator)



\- Converts captions into numerical sequences.

\- Uses an embedding layer.

\- Combines image features with text representations.

\- Predicts the next word sequentially.

\- Stops generation when the end token is reached.



\## 📊 Dataset Information



\### Flickr8k Dataset



\*\*Important: This model is trained specifically on the Flickr8k dataset.\*\*



Dataset details:



| Information | Details |

|---|---|

| Dataset | Flickr8k |

| Images | Approximately 8,000 |

| Captions per image | 5 |

| Total captions | Approximately 40,000 |

| Task | Image Caption Generation |



Dataset source:



\[Flickr8k Dataset – Kaggle](https://www.kaggle.com/datasets/adityajn105/flickr8k)



\### Dataset Limitation



The model learns image-caption relationships from the Flickr8k dataset.



Therefore:

\- It performs best on image content similar to the training dataset.

\- It may generate incorrect captions for unfamiliar objects or complex scenes.

\- It is not a universal image recognition or captioning system.

\- Prediction quality depends on the training data and learned visual-language relationships.



The dataset is not included in this repository. Download it separately and follow its applicable terms of use.



\## 🛠️ Technology Stack



| Technology | Usage |

|---|---|

| Python | Programming |

| TensorFlow | Deep Learning |

| Keras | Neural Network implementation |

| MobileNetV2 | Image feature extraction |

| LSTM | Caption generation |

| NumPy | Numerical processing |

| Pandas | Dataset preprocessing |

| Pillow | Image processing |

| Streamlit | Web application |



\## 📁 Project Structure



```text

image-caption-generator/

│

├── assets/

│   └── app-screenshot.webp

│

├── dataset/

│   ├── Images/

│   ├── captions.txt

│   └── cleaned\_captions.csv

│

├── demo\_images/

│

├── app.py

├── check\_dataset.py

├── preprocess\_captions.py

├── extract\_features.py

├── train\_model.py

├── find\_demo\_images.py

│

├── caption\_model.keras

├── tokenizer.pkl

├── max\_length.txt

├── image\_features.npy

│

├── requirements.txt

├── .gitignore

└── README.md

```



\*Some large dataset and generated files may be excluded from the GitHub repository.\*



\## ⚙️ Installation and Setup



\### Prerequisites



\- Python 3.10–3.12

\- pip

\- Git



\### Step 1: Clone the repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd image-caption-generator

```



\### Step 2: Create a virtual environment



```bash

python -m venv venv

```



Activate on Windows:



```powershell

venv\\Scripts\\activate

```



\### Step 3: Install dependencies



```bash

pip install -r requirements.txt

```



\### Step 4: Prepare trained model files



Ensure these files exist in the project root:



\- `caption\_model.keras`

\- `tokenizer.pkl`

\- `max\_length.txt`



These files are required to run the application.



If they are not included in the repository, obtain them separately before running the app.



\### Step 5: Run the application



```bash

streamlit run app.py

```



Open the local URL displayed in your terminal.



\## 🔬 Training Workflow



The training pipeline consists of:



1\. Load Flickr8k images and captions.

2\. Clean captions and convert text to lowercase.

3\. Remove punctuation and unnecessary characters.

4\. Add `startseq` and `endseq` tokens.

5\. Extract image features using MobileNetV2.

6\. Tokenize captions into numerical sequences.

7\. Train the CNN + LSTM caption generation model.

8\. Save the trained model and tokenizer.

9\. Use the saved model for caption generation.



\### Training Configuration



| Parameter | Value |

|---|---|

| Dataset | Flickr8k |

| CNN | MobileNetV2 |

| Image size | 224 × 224 |

| Feature dimensions | 1280 |

| Embedding dimension | 128 |

| LSTM units | 128 |

| Dropout | 0.3 |

| Batch size | 16 |

| Maximum epochs | 15 |

| Early stopping | Enabled |

| Completed epochs | 12 |



\## 🖥️ Application Workflow



1\. Launch the Streamlit application.

2\. Upload an image.

3\. Preview the uploaded image.

4\. Click Generate Caption.

5\. The CNN extracts image features.

6\. The LSTM generates a caption.

7\. Display the generated caption.



\## ⚠️ Limitations



\- Training is based on the Flickr8k


# -image-caption-generator
bce43c65d68664d4d8c3567a63b6bbbd962ddffe
