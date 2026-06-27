import base64
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ==========================================
# 1. LOAD AI ENGINE & ASSETS
# ==========================================
MODEL_PATH = "models/final_emotion_detector.keras"
model = tf.keras.models.load_model(MODEL_PATH)

# Strictly alphabetical order (Matches Keras internal class indices 0 to 6)
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# OpenCV Face Detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

print("==================================================")
print(" 🦇 WAYNE ENTERPRISES : NEURAL ENGINE ONLINE ")
print("==================================================")


def preprocess_and_classify(base64_str):
    # Step A: Strip the Data-URL header if frontend sent it (e.g. "data:image/jpeg;base64,/9j/...")
    if "," in base64_str:
        base64_str = base64_str.split(",")[1]
        
    # Step B: Decode base64 to OpenCV BGR Image Matrix
    img_bytes = base64.b64decode(base64_str)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Corrupted image payload received.")

    # Step C: Convert to Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Step D: Face Detection
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

    if len(faces) > 0:
        # Trick: Agar frame me 2 log hain, toh sabse bade chehre (Max Area) ko pick karo
        x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
        
        # 10% Padding add kar rahe hain taaki forehead aur chin na katein
        pad_w, pad_h = int(w * 0.1), int(h * 0.1)
        y1 = max(0, y - pad_h)
        y2 = min(gray.shape[0], y + h + pad_h)
        x1 = max(0, x - pad_w)
        x2 = min(gray.shape[1], x + w + pad_w)
        
        face_roi = gray[y1:y2, x1:x2]
    else:
        # Fallback: Agar OpenCV face pakadne me fail ho jaye, toh pura frame CNN ko de do
        face_roi = gray

    # Step E: Tensor Transformation (48x48 -> Normalize -> Reshape)
    resized = cv2.resize(face_roi, (48, 48))
    normalized = resized / 255.0
    tensor = normalized.reshape(1, 48, 48, 1)

    # Step F: Silent Prediction (verbose=0 rakha hai taaki terminal spam na ho)
    preds = model.predict(tensor, verbose=0)[0]
    win_idx = np.argmax(preds)
    
    detected_emotion = EMOTIONS[win_idx]
    confidence_score = round(float(preds[win_idx]) * 100, 2)

    return detected_emotion, confidence_score


# ==========================================
# 2. FLASK SERVER ROUTES
# ==========================================

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict_base64', methods=['POST'])
def predict_base64():
    try:
        payload = request.get_json()
        if not payload or 'image' not in payload:
            return jsonify({"error": "No media payload provided"}), 400

        emotion, confidence = preprocess_and_classify(payload['image'])
        
        return jsonify({
            "emotion": emotion,
            "confidence": confidence
        })

    except Exception as e:
        print(f"[ERROR] Inference Pipeline Failed: {e}")
        # Crash Protection: Server band nahi hoga, frontend ko Error handle karne bolega
        return jsonify({"emotion": "Neutral", "confidence": 0.0}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)