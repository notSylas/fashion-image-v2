"""Streamlit demo: upload a clothing/footwear image, get a live prediction
with confidence scores and a Grad-CAM explanation of the model's reasoning.
"""

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from src.config import CLASS_NAMES, CUSTOM_CNN_PATH
from src.gradcam import make_gradcam_heatmap, overlay_heatmap


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(CUSTOM_CNN_PATH)


def preprocess_image(pil_image, invert):
    img = pil_image.convert("L").resize((28, 28))
    array = np.array(img).astype("float32") / 255.0
    if invert:
        array = 1.0 - array
    return array.reshape(1, 28, 28, 1)


st.set_page_config(page_title="Fashion Item Classifier", layout="centered")
st.title("Fashion Item Classifier")
st.write(
    "Upload a photo of a clothing or footwear item. The model was trained on "
    "Fashion-MNIST (light garment on a dark background), so if your photo has "
    "a light background, check **Invert colors** below for a better prediction."
)

model = load_model()

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])
invert = st.checkbox("Invert colors (use for photos with a light/white background)")

if uploaded_file:
    pil_image = Image.open(uploaded_file)
    img_array = preprocess_image(pil_image, invert)

    predictions = model.predict(img_array, verbose=0)[0]
    predicted_label = CLASS_NAMES[np.argmax(predictions)]
    confidence = np.max(predictions) * 100

    heatmap = make_gradcam_heatmap(img_array, model)
    overlay = overlay_heatmap(img_array[0], heatmap)

    col1, col2 = st.columns(2)
    with col1:
        st.image(pil_image, caption="Uploaded Image", width=224)
    with col2:
        st.image(overlay, caption="Grad-CAM: Where the Model Looked", width=224)

    st.success(f"Prediction: **{predicted_label}** ({confidence:.2f}% confidence)")
    st.bar_chart({name: float(predictions[i]) for i, name in enumerate(CLASS_NAMES)})
