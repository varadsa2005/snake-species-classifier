
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
import os
from snake_info import snake_info

# Load Model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/mobilenet_v1.keras")

model = load_model()

# Get Class Names
train_path = "datasets/slithering-serpents-image-classification-dataset/dataset/dataset/train"

class_names = sorted(
    [
        folder
        for folder in os.listdir(train_path)
        if os.path.isdir(os.path.join(train_path, folder))
    ]
)

# Title
st.title("🐍 AI Snake Species & Safety Assistant")

st.markdown("""
### AI Powered Snake Species Classifier

Upload a snake image and the model will predict the species using
a MobileNetV2 deep learning model trained on 80 snake species.
""")

# Upload Image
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

    # Resize Image
    image = image.resize((224, 224))

    img_array = np.array(image)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    # Predict
    predictions = model.predict(img_array)

    # Best Prediction
    predicted_class = np.argmax(
        predictions[0]
    )

    predicted_species = class_names[
        predicted_class
    ]

    confidence = (
        predictions[0][predicted_class] * 100
    )

    # Prediction Result
    st.success(
        f"🐍 Predicted Species: {predicted_species}"
    )

    st.subheader(
        f"Confidence: {confidence:.2f}%"
    )

    st.progress(
        float(confidence / 100)
    )

    # Low Confidence Warning
    if confidence < 70:
        st.warning(
            "⚠️ Prediction confidence is low. Please verify with an expert."
        )

    # Snake Information
    if predicted_species in snake_info:

        info = snake_info[predicted_species]

        st.subheader("Snake Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Venomous",
                info["venomous"]
            )

        with col2:
            st.metric(
                "Danger",
                info["danger"]
            )

        with col3:
            st.metric(
                "Risk Level",
                info["danger"]
        )
        st.write(
            f"🌍 Habitat: {info['habitat']}"
        )

        st.write(
            f"📖 Description: {info['description']}"
        )

        st.write(
            f"🩹 First Aid: {info['first_aid']}"
        )

        if info["venomous"] == "Yes":

            st.error(
                "🚨 Venomous Snake Detected. Seek professional medical assistance immediately if bitten."
            )

        else:

            st.success(
                "✅ This species is generally considered non-venomous."
            )
    else:
            st.info(
                 "Detailed information for this species is not yet available."
            )
    # Top 5 Predictions
    st.subheader(
        "Top 5 Predictions"
    )

    top5 = np.argsort(
        predictions[0]
    )[-5:][::-1]

    top5_data = []

    for i in top5:

        top5_data.append(
            {
                "Species": class_names[i],
                "Confidence (%)": round(
                    predictions[0][i] * 100,
                    2
                )
            }
        )

    df = pd.DataFrame(
        top5_data
    )

    st.dataframe(
        df,
        use_container_width=True
    )

# Medical Disclaimer
st.warning(
    "⚠️ This prediction is AI-generated and should not be used for medical emergencies. Always consult wildlife experts or medical professionals."
)

st.markdown("---")

st.markdown("---")

st.markdown(
    """
    **Developed by Varad Arsude**  
    IIIT Raichur | TensorFlow | MobileNetV2 | Streamlit
    """
)
