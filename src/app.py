import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Load Model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/mobilenet_v1.keras")

model = load_model()

# Get class names directly from folders (No TensorFlow dataset creation)
train_path = "datasets/slithering-serpents-image-classification-dataset/dataset/dataset/train"
class_names = sorted(
    [folder for folder in os.listdir(train_path)
     if os.path.isdir(os.path.join(train_path, folder))]
)

# Title
st.title("🐍 Snake Species Classifier")

st.write(
    "Upload a snake image and the model will predict the species."
)

# Upload
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    # Resize
    image = image.resize((224, 224))

    img_array = np.array(image)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    # MobileNet preprocessing
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(
        img_array
    )

    # Prediction
    predictions = model.predict(img_array)

    # Best Prediction
    predicted_class = np.argmax(predictions[0])

    st.success(
        f"Predicted Species: {class_names[predicted_class]}"
    )

    st.subheader(
        f"Confidence: {predictions[0][predicted_class] * 100:.2f}%"
    )

    # Top 5 Predictions
    st.subheader("Top 5 Predictions")

    top5 = np.argsort(
        predictions[0]
    )[-5:][::-1]

    for i in top5:
        st.write(
            f"{class_names[i]} : {predictions[0][i] * 100:.2f}%"
        )