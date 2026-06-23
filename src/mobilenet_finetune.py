import tensorflow as tf

# Load Dataset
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

# Faster Data Loading
train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)
val_dataset = val_dataset.prefetch(tf.data.AUTOTUNE)

# Data Augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1)
])

# MobileNetV2
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224,224,3),
    include_top=False,
    weights='imagenet'
)

# Fine Tuning
base_model.trainable = True

# Freeze all layers except last 30
for layer in base_model.layers[:-10]:
    layer.trainable = False

# Count trainable layers
count = 0
for layer in base_model.layers:
    if layer.trainable:
        count += 1

print("Trainable MobileNet Layers:", count)

# Build Model
inputs = tf.keras.Input(shape=(224,224,3))

x = data_augmentation(inputs)

x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dense(
    128,
    activation='relu'
)(x)

x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    80,
    activation='softmax'
)(x)

model = tf.keras.Model(inputs, outputs)

# Compile with very small learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print(model.summary())

# Early Stopping
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=2,
    restore_best_weights=True
)

# Save Best Model
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "models/mobilenet_finetuned_v1.keras",
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

# Train
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=5,
    callbacks=[early_stop, checkpoint]
)

print("Fine Tuning Completed Successfully")

print(
    "\nBest Training Accuracy:",
    max(history.history['accuracy'])
)

print(
    "\nBest Validation Accuracy:",
    max(history.history['val_accuracy'])
)