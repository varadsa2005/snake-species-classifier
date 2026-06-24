import tensorflow as tf

train_dataset = tf.keras.utils.image_dataset_from_directory(
    "datasets/slithering-serpents-image-classification-dataset/dataset/dataset/train",
    image_size=(224,224),
    batch_size=32,
    shuffle=False
)

print("\nTotal Classes:", len(train_dataset.class_names))

print("\nFirst 20 Classes:\n")
for i, name in enumerate(train_dataset.class_names[:20]):
    print(i, "->", name)