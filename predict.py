import tensorflow as tf
import numpy as np
import cv2

# ==========================
# Load Trained Model
# ==========================

model = tf.keras.models.load_model("models/final_emotion_detector.keras")

print("✅ Model Loaded Successfully")

# ==========================
# Emotion Labels
# ==========================

emotions = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]

# ==========================
# Image Path
# ==========================

image_path = input("Enter Image Path : ")

# Read Image
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if image is None:
    print("❌ Image not found!")
    exit()

# Resize
image = cv2.resize(image, (48, 48))

# Normalize
image = image / 255.0

# Reshape
image = image.reshape(1, 48, 48, 1)

# ==========================
# Prediction
# ==========================

prediction = model.predict(image)

predicted_class = np.argmax(prediction)

confidence = np.max(prediction) * 100

print("\n==========================")
print("Predicted Emotion :", emotions[predicted_class])
print("Confidence : {:.2f}%".format(confidence))
print("==========================")

print(prediction)
print("Predicted Index:", np.argmax(prediction))