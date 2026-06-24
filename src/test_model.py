import tensorflow as tf

# Load model
model = tf.keras.models.load_model(
    "models/mobilenet_v1.keras"
)

# Load test dataset
test_dataset = tf.keras.utils.image_dataset_from_directory(
    "datasets/slithering-serpents-image-classification-dataset/dataset/dataset/test",
    image_size=(224,224),
    batch_size=32,
    shuffle=False
)

# Evaluate
loss, accuracy = model.evaluate(test_dataset)

print("\nTest Accuracy:", accuracy)
print("Test Loss:", loss)