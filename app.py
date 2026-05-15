import cv2
import pickle
import numpy as np
import streamlit as st

from PIL import Image

from skimage.feature import hog

# Load Model
with open("models/svm_model.pkl", "rb") as file:

    model = pickle.load(file)

# Page Config
st.set_page_config(
    page_title="Cat vs Dog Classifier",
    page_icon="🐶",
    layout="centered"
)

# Title
st.title("🐱 Cat vs Dog Classifier 🐶")

st.write(
    "Upload an image and the model will predict whether it is a cat or a dog using HOG features and an SVM classifier."
)

# File Upload
uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

# Prediction
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    # Convert Image to Array
    img = np.array(image)

    # Convert to Grayscale
    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Resize Image
    img = cv2.resize(img, (128, 128))

    # Extract HOG Features
    features = hog(
        img,
        pixels_per_cell=(8,8),
        cells_per_block=(2,2)
    )

    # Reshape for Prediction
    features = features.reshape(1, -1)

    # Prediction Probabilities
    probabilities = model.predict_proba(features)[0]

    prediction = np.argmax(probabilities)

    confidence = probabilities[prediction] * 100

    st.subheader("Prediction Result")

    # Output
    if prediction == 0:

        st.success(f"🐱 Cat ({confidence:.2f}% confidence)")

    else:

        st.success(f"🐶 Dog ({confidence:.2f}% confidence)")

    # Probability Bars
    st.subheader("Prediction Confidence")

    st.write(f"🐱 Cat: {probabilities[0] * 100:.2f}%")

    st.progress(float(probabilities[0]))

    st.write(f"🐶 Dog: {probabilities[1] * 100:.2f}%")

    st.progress(float(probabilities[1]))

    st.caption(
        "This model uses HOG feature extraction with an SVM classifier trained on the Dogs vs Cats dataset."
    )