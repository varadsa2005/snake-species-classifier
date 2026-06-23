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

# Model
model = tf.keras.Sequential([
    tf.keras.Input(shape=(224,224,3)),

    data_augmentation,

    tf.keras.layers.Rescaling(1./255),

    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, (3,3), activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(80, activation='softmax')
])

# Compile
model.compile(
    optimizer='adam',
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
    "best_snake_model.keras",
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

# Train
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=6,
    callbacks=[early_stop, checkpoint]
)

print("Training Completed Successfully")

# Final Metrics
print("\nTraining Accuracy:", max(history.history['accuracy']))
print("Validation Accuracy:", max(history.history['val_accuracy']))