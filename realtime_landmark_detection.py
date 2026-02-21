
import cv2
import mediapipe as mp
import numpy as np
import os
import pyttsx3
from collections import deque, Counter
from tensorflow.keras.models import load_model

# =============================
# CONFIGURATION
# =============================
MODEL_PATH = "model/landmark_model.h5"
DATA_DIR = "landmark_data"
CAMERA_INDEX = 1      # Change to 0 if camera doesn't open
SMOOTHING_FRAMES = 15
CONFIDENCE_THRESHOLD = 0.75

# =============================
# LOAD MODEL & LABELS
# =============================
print("[INFO] Loading landmark model...")
model = load_model(MODEL_PATH)

labels = sorted([f.replace(".csv", "") for f in os.listdir(DATA_DIR) if f.endswith(".csv")])
print("[INFO] Labels loaded:", labels)

# =============================
# TEXT TO SPEECH
# =============================
engine = pyttsx3.init()

# =============================
# MEDIAPIPE SETUP
# =============================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# =============================
# CAMERA
# =============================
cap = cv2.VideoCapture(0)

prediction_buffer = deque(maxlen=SMOOTHING_FRAMES)
current_letter = ""
current_word = ""

# =============================
# UI DRAW FUNCTION
# =============================
def draw_ui(frame, h, w):
    # Top bar
    cv2.rectangle(frame, (0, 0), (w, 60), (30, 30, 30), -1)
    cv2.putText(
        frame,
        "Landmark-Based Sign Language Recognition",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    # Bottom bar
    cv2.rectangle(frame, (0, h - 60), (w, h), (30, 30, 30), -1)
    cv2.putText(
        frame,
        "SPACE: Confirm | BACKSPACE: Delete | S: Speak | Q: Quit",
        (20, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        2
    )

# =============================
# MAIN LOOP
# =============================
print("[INFO] Starting real-time detection...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Camera not accessible")
        break

    h, w, _ = frame.shape
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    draw_ui(frame, h, w)

    detected_this_frame = False
    confidence = 0.0

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:

            row = []
            for lm in hand.landmark:
                row.extend([lm.x, lm.y, lm.z])

            row = np.array(row).reshape(1, -1)

            preds = model.predict(row, verbose=0)
            confidence = np.max(preds)
            pred_label = labels[np.argmax(preds)]

            if confidence > CONFIDENCE_THRESHOLD:
                prediction_buffer.append(pred_label)
                current_letter = Counter(prediction_buffer).most_common(1)[0][0]
                detected_this_frame = True

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    if not detected_this_frame:
        prediction_buffer.clear()
        current_letter = ""

    # -----------------------------
    # DISPLAY DETECTED LETTER
    # -----------------------------
    cv2.rectangle(frame, (20, 80), (300, 150), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"Detected: {current_letter}",
        (30, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    # Confidence bar
    bar_width = int(200 * confidence)
    cv2.rectangle(frame, (30, 140), (30 + bar_width, 155), (0, 255, 0), -1)
    cv2.rectangle(frame, (30, 140), (230, 155), (255, 255, 255), 2)

    # -----------------------------
    # DISPLAY CURRENT WORD
    # -----------------------------
    cv2.rectangle(frame, (320, 80), (w - 20, 150), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"Word: {current_word}",
        (330, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Landmark Sign Recognition", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):  # Confirm letter
        if current_letter:
            current_word += current_letter
            prediction_buffer.clear()

    elif key == 8:  # BACKSPACE
        current_word = current_word[:-1]

    elif key == ord('s'):  # Speak word
        if current_word:
            engine.say(current_word)
            engine.runAndWait()

    elif key == ord('q'):  # Quit
        break

cap.release()
cv2.destroyAllWindows()