
import streamlit as st
import numpy as np
import pickle
import tensorflow as tf

from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="ImageCaption AI",
    page_icon="📸",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #0b1020;
    color: #f8fafc;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.hero {
    text-align: center;
    padding: 35px 10px 30px 10px;
}

.hero-tag {
    display: inline-block;
    background: #172554;
    color: #93c5fd;
    border: 1px solid #1e40af;
    padding: 7px 16px;
    border-radius: 30px;
    font-size: 13px;
    margin-bottom: 18px;
}

.hero h1 {
    font-size: 46px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 12px;
}

.hero p {
    color: #94a3b8;
    font-size: 16px;
}

.section-title {
    color: #e2e8f0;
    font-size: 19px;
    font-weight: 700;
    margin-bottom: 14px;
}

.upload-card {
    background: #111a2e;
    border: 1px solid #26334d;
    border-radius: 18px;
    padding: 22px;
    min-height: 250px;
}

.result-card {
    background: #111a2e;
    border: 1px solid #26334d;
    border-radius: 18px;
    padding: 22px;
    margin-top: 20px;
}

.caption-text {
    color: #ffffff;
    font-size: 22px;
    line-height: 1.6;
    font-weight: 600;
}

div[data-testid="stFileUploader"] {
    background: #111a2e;
    border: 1px dashed #475569;
    border-radius: 14px;
    padding: 16px;
}

div.stButton > button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    border: 1px solid #93c5fd;
    color: white;
}

div[data-testid="stImage"] img {
    border-radius: 14px;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 13px;
    padding: 35px 0 10px 0;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <div class="hero-tag">✦ AI POWERED IMAGE UNDERSTANDING</div>
    <h1>ImageCaption AI</h1>
    <p>Turn your images into meaningful words using Deep Learning.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- LOAD MODELS ----------------

@st.cache_resource
def load_models():

    model = tf.keras.models.load_model("caption_model.keras")

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open("max_length.txt", "r") as f:
        max_length = int(f.read())

    cnn = MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg"
    )

    return model, tokenizer, max_length, cnn


# ---------------- FEATURE EXTRACTION ----------------

def extract_features(image, cnn):

    image = image.convert("RGB").resize((224, 224))
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = preprocess_input(image)

    return cnn.predict(image, verbose=0)


# ---------------- CAPTION GENERATION ----------------

def generate_caption(model, tokenizer, max_length, feature):

    caption = ["startseq"]

    for _ in range(max_length):

        sequence = tokenizer.texts_to_sequences(
            [" ".join(caption)]
        )[0]

        sequence = pad_sequences(
            [sequence],
            maxlen=max_length,
            padding="pre",
            truncating="pre"
        )

        prediction = model.predict(
            [feature, sequence],
            verbose=0
        )

        probabilities = prediction[0, -1, :].copy()

        probabilities[0] = 0

        start_index = tokenizer.word_index.get("startseq")

        if start_index is not None:
            probabilities[start_index] = 0

        word_index = int(np.argmax(probabilities))
        word = tokenizer.index_word.get(word_index)

        if word is None or word == "endseq":
            break

        caption.append(word)

    return " ".join(caption[1:])


# ---------------- MAIN APPLICATION ----------------

st.markdown('<div class="section-title">📤 Upload your image</div>',
            unsafe_allow_html=True)

left, right = st.columns([1, 1], gap="large")

with left:

    uploaded_file = st.file_uploader(
        "Drag and drop your image here",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG"
    )

    st.caption("Maximum recommended image size: 10 MB")

    if uploaded_file:

        if st.button("✨ Generate Caption", use_container_width=True):

            image = Image.open(uploaded_file)

            try:
                with st.spinner("AI is analyzing your image..."):

                    model, tokenizer, max_length, cnn = load_models()

                    feature = extract_features(image, cnn)

                    caption = generate_caption(
                        model,
                        tokenizer,
                        max_length,
                        feature
                    )

                st.session_state["caption"] = caption
                st.session_state["image_name"] = uploaded_file.name

            except Exception as e:
                st.error(f"Something went wrong: {e}")

with right:

    st.markdown('<div class="section-title">🖼️ Image Preview</div>',
                unsafe_allow_html=True)

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, use_container_width=True)
    else:
        st.markdown("""
        <div class="upload-card" style="text-align:center; padding-top:75px;">
            <div style="font-size:55px;">🌄</div>
            <h3 style="color:white;">Your image will appear here</h3>
            <p style="color:#94a3b8;">Upload an image to get started.</p>
        </div>
        """, unsafe_allow_html=True)


# ---------------- RESULT ----------------

if st.session_state.get("caption"):

    st.markdown("---")

    st.markdown("""
    <div class="section-title">✨ AI Generated Caption</div>
    """, unsafe_allow_html=True)

    st.markdown(
        f'<div class="result-card"><div class="caption-text">'
        f'{st.session_state["caption"]}'
        f'</div></div>',
        unsafe_allow_html=True
    )

    st.caption("Use the copy icon below to copy your generated caption.")

    st.code(st.session_state["caption"], language=None)

    if st.button("🔄 Generate Another Caption"):
        st.session_state.pop("caption", None)
        st.rerun()


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    Built with ❤️ using Python, Streamlit and TensorFlow
    <br><br>
    ImageCaption AI | Deep Learning Project
</div>
""", unsafe_allow_html=True)


