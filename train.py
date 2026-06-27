# ==========================================
# Emotion Detector - CNN Training
# ==========================================

import warnings
warnings.filterwarnings("ignore")

import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras import Input
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    BatchNormalization
)

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ==========================================
# TensorFlow Information
# ==========================================

print("="*50)
print("TensorFlow Imported Successfully")
print("TensorFlow Version :", tf.__version__)
print("="*50)

# ==========================================
# Dataset Paths
# ==========================================

train_path = "dataset/train"
val_path = "dataset/val"
test_path = "dataset/test"

# ==========================================
# Image Preprocessing
# ==========================================

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(
    rescale=1./255
)

# ==========================================
# Load Training Dataset
# ==========================================

train_generator = train_datagen.flow_from_directory(
    train_path,
    target_size=(48,48),
    color_mode="grayscale",
    batch_size=32,
    class_mode="categorical"
)

# ==========================================
# Load Validation Dataset
# ==========================================

val_generator = test_datagen.flow_from_directory(
    val_path,
    target_size=(48,48),
    color_mode="grayscale",
    batch_size=32,
    class_mode="categorical"
)

# ==========================================
# Load Test Dataset
# ==========================================

test_generator = test_datagen.flow_from_directory(
    test_path,
    target_size=(48,48),
    color_mode="grayscale",
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)

# ==========================================
# Build CNN Model
# ==========================================

model = Sequential()

model.add(Input(shape=(48,48,1)))

# Block 1
model.add(Conv2D(32,(3,3),activation="relu"))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))

# Block 2
model.add(Conv2D(64,(3,3),activation="relu"))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))

# Block 3
model.add(Conv2D(128,(3,3),activation="relu"))
model.add(BatchNormalization())
model.add(MaxPooling2D(pool_size=(2,2)))

# Flatten
model.add(Flatten())

# Dense Layer
model.add(Dense(256,activation="relu"))
model.add(Dropout(0.5))

# Output Layer
model.add(Dense(7,activation="softmax"))

# ==========================================
# Model Summary
# ==========================================

model.summary()

# ==========================================
# Compile Model
# ==========================================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ==========================================
# Callbacks
# ==========================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=15,    # Patience badha diya hai
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "models/emotion_detector.keras",
    monitor="val_accuracy",
    save_best_only=True
)

# ==========================================
# Train Model
# ==========================================

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=100,      # Epochs badha diye hain
    callbacks=[early_stop, checkpoint]
)

# ==========================================
# Evaluate Model
# ==========================================

test_loss, test_accuracy = model.evaluate(test_generator)

print("\nTest Accuracy :", test_accuracy)

# ==========================================
# Save Final Model
# ==========================================

model.save("models/final_emotion_detector.keras")

print("\nModel Saved Successfully.")

# ==========================================
# Accuracy Graph
# ==========================================

plt.figure(figsize=(8,5))

plt.plot(history.history["accuracy"],label="Training Accuracy")
plt.plot(history.history["val_accuracy"],label="Validation Accuracy")

plt.title("Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid(True)

plt.show()

# ==========================================
# Loss Graph
# ==========================================

plt.figure(figsize=(8,5))

plt.plot(history.history["loss"],label="Training Loss")
plt.plot(history.history["val_loss"],label="Validation Loss")

plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)

plt.show()

print("="*60)
print("Emotion Detector Model Trained Successfully")
print("="*60)

print(train_generator.class_indices)