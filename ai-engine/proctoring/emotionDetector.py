# ai-engine/proctoring/emotionDetector.py
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os
import logging
from PIL import Image
import base64
import io
import re

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load pre-trained models (you can replace with your own)
# Example: Emotion model from Kaggle FER2013 (7 emotions)
EMOTION_MODEL_PATH = "models/emotion_model.h5"
GAZE_MODEL_PATH = "models/gaze_model.h5"

# Emotion labels
EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

class EmotionDetector:
    def __init__(self):
        self.emotion_model = None
        self.gaze_model = None
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self._load_models()

    def _load_models(self):
        """Load pre-trained models"""
        try:
            if os.path.exists(EMOTION_MODEL_PATH):
                self.emotion_model = load_model(EMOTION_MODEL_PATH)
                logger.info("✅ Emotion model loaded")
            else:
                logger.warning("⚠️ Emotion model not found. Using mock mode.")
                self.emotion_model = None

            if os.path.exists(GAZE_MODEL_PATH):
                self.gaze_model = load_model(GAZE_MODEL_PATH)
                logger.info("✅ Gaze model loaded")
            else:
                logger.warning("⚠️ Gaze model not found. Using mock mode.")
                self.gaze_model = None

        except Exception as e:
            logger.error(f"❌ Model loading failed: {str(e)}")
            self.emotion_model = None
            self.gaze_model = None

    def detect_face(self, gray_image):
        """Detect face in a grayscale image and return cropped face region"""
        faces = self.face_cascade.detectMultiScale(gray_image, 1.3, 5)

        if len(faces) == 0:
            return None

        # Take the largest face
        (x, y, w, h) = max(faces, key=lambda rect: rect[2] * rect[3])
        face_crop = gray_image[y:y+h, x:x+w]
        return face_crop, (x, y, w, h)

    def predict_emotion(self, face_img):
        """Predict emotion from face image"""
        if self.emotion_model is None:
            # Mock mode for demo
            import random
            mock_emotions = ["neutral", "happy", "sad", "surprise", "fear"]
            return random.choice(mock_emotions), random.random()

        # Preprocess for model
        resized = cv2.resize(face_img, (48, 48))
        normalized = resized / 255.0
        reshaped = np.reshape(normalized, (1, 48, 48, 1))

        # Predict
        prediction = self.emotion_model.predict(reshaped)
        emotion_idx = np.argmax(prediction)
        confidence = float(np.max(prediction))
        emotion = EMOTIONS[emotion_idx]

        return emotion, confidence

    def detect_objects_in_environment(self, gray_image):
        """Simple object detection (e.g., phone, multiple faces)"""
        # For MVP: use basic heuristics or mock
        # In production: integrate YOLO, SSD, or MediaPipe

        # Mock: if image is too bright or too dark → flag lighting issue
        mean_brightness = np.mean(gray_image)
        objects = []

        if mean_brightness < 50:
            objects.append("dark_environment")
        elif mean_brightness > 200:
            objects.append("overexposed")

        # Count faces (if more than 1 → flag)
        faces = self.face_cascade.detectMultiScale(gray_image, 1.1, 4)
        if len(faces) > 1:
            objects.append("multiple_faces_detected")

        # Mock phone detection (in real: use object detection model)
        if len(faces) == 1 and np.random.random() > 0.95:  # 5% chance for demo
            objects.append("phone_detected")

        return objects

    def analyze_frame(self, image, user_id=None, exam_id=None):
        """
        Main analysis function called by backend
        Returns structured JSON for ExamGenie backend
        """
        try:
            result = {
                "emotion": "neutral",
                "confidence": 0.0,
                "suspicious": False,
                "alert": None,
                "gazeDirection": "center",
                "objectsDetected": [],
                "environment": "normal"
            }

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Step 1: Detect face
            face_data = self.detect_face(gray)
            if face_data is None:
                result["alert"] = "No face detected. Please look at the camera."
                result["suspicious"] = True
                return result

            face_img, face_rect = face_data

            # Step 2: Predict emotion
            emotion, confidence = self.predict_emotion(face_img)
            result["emotion"] = emotion
            result["confidence"] = confidence

            # Step 3: Flag non-neutral emotions for feedback (not cheating)
            if emotion in ["fear", "sad", "angry"] and confidence > 0.6:
                result["alert"] = f"Detected {emotion} expression. Need help with this question?"

            # Step 4: Detect objects in environment
            objects = self.detect_objects_in_environment(gray)
            result["objectsDetected"] = objects

            if "phone_detected" in objects or "multiple_faces_detected" in objects:
                result["suspicious"] = True
                result["alert"] = "Suspicious activity detected: " + ", ".join(objects)

            # Step 5: Mock gaze detection
            if self.gaze_model:
                # Implement real gaze model here
                result["gazeDirection"] = "center"
            else:
                # Mock: random gaze for demo
                result["gazeDirection"] = np.random.choice(["left", "right", "center", "down"])

            if result["gazeDirection"] in ["left", "right"] and confidence > 0.7:
                result["alert"] = "Looking away from screen frequently."

            logger.info(f"✅ Analysis complete for user {user_id} in exam {exam_id}: {emotion} ({confidence:.2f})")

            return result

        except Exception as e:
            logger.error(f"❌ Analysis failed for user {user_id} in exam {exam_id}: {str(e)}")
            return {
                "emotion": "error",
                "confidence": 0.0,
                "suspicious": False,
                "alert": "Analysis failed. Continuing exam.",
                "gazeDirection": "unknown",
                "objectsDetected": [],
                "environment": "error"
            }

# =============================
# FLASK ENDPOINT (for backend)
# =============================
from flask import Flask, request, jsonify

app = Flask(__name__)
detector = EmotionDetector()

@app.route('/analyze-frame', methods=['POST'])
def analyze_frame_endpoint():
    data = request.get_json()
    if not data:
        return jsonify({"error": "Invalid JSON payload"}), 400

    base64_image = data.get('imageBase64')
    user_id = data.get('userId')
    exam_id = data.get('examId')

    if not base64_image:
        return jsonify({"error": "Image data (imageBase64) not found"}), 400

    try:
        # Decode the base64 string
        # Remove header if present (e.g., "data:image/jpeg;base64,")
        image_data = re.sub('^data:image/.+;base64,', '', base64_image)
        image_bytes = base64.b64decode(image_data)
        
        # Convert bytes to a PIL Image
        pil_image = Image.open(io.BytesIO(image_bytes))
        
        # Convert PIL Image to an OpenCV image (numpy array)
        # PIL is RGB, OpenCV is BGR
        open_cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    except (base64.binascii.Error, IOError) as e:
        logger.error(f"Image decoding failed: {e}")
        return jsonify({"error": "Invalid image data"}), 400

    result = detector.analyze_frame(open_cv_image, user_id, exam_id)
    return jsonify(result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)
