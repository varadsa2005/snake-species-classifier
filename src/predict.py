import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# Load trained model
model = tf.keras.models.load_model(
    "models/snake_cnn_v1.keras"
)

# Get class names from training dataset
train_dataset = tf.keras.utils.image_dataset_from_directory(
    "datasets/slithering-serpents-image-classification-dataset/dataset/dataset/train",
    image_size=(224,224),
    batch_size=32
)

class_names = train_dataset.class_names

# Test image path
img_path = "datasets/slithering-serpents-image-classification-dataset/dataset/dataset/test/Indian cobra/Indian cobra__1.jpeg"

# Load image
img = image.load_img(
    img_path,
    target_size=(224,224)
)

# Convert image to array
img_array = image.img_to_array(img)

# Add batch dimension
img_array = np.expand_dims(img_array, axis=0)

# Predict
predictions = model.predict(img_array)

# Best prediction
top5 = np.argsort(predictions[0])[-5:][::-1]

print("\nTop 5 Predictions:\n")

for i in top5:
    print(
        f"{class_names[i]} : {predictions[0][i]*100:.2f}%"
    )

print("\nConfidence:")
print(f"{predictions[0][predicted_index]*100:.2f}%")