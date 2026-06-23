import tensorflow as tf

train_dataset = tf.keras.utils.image_dataset_from_directory(
    "datasets/slithering-serpents-image-classification-dataset/dataset/dataset/train",
    image_size=(224,224),
    batch_size=32
)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    "datasets/slithering-serpents-image-classification-dataset/dataset/dataset/val",
    image_size=(224,224),
    batch_size=32
)

print("Train Classes:", len(train_dataset.class_names))
print("Validation Dataset Loaded")