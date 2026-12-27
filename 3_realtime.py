"""
Real-time Detection so that the model can take images and frames as input
Run with: venv_tf activated
Press Q to quit
"""

import cv2
import numpy as np
import os
from collections import deque, Counter
from tensorflow.keras.models import load_model

MODEL_PATH = 'sign_model.h5'
LABEL_PATH = 'label_map.npy'
THRESHOLD  = 0.80
GESTURES   = ['hello', 'i_love_you', 'ok', 'peace', 'thank_you', 'yes']

if not os.path.exists(MODEL_PATH):
    print(f"ERROR: {MODEL_PATH} not found. Run 2_train_model.py first.")
    exit()

model     = load_model(MODEL_PATH)
label_map = np.load(LABEL_PATH, allow_pickle=True).item()
print("Model loaded. Gestures:", GESTURES)

import mediapipe as mp
mp_hands = mp.solutions.hands
mp_pose  = mp.solutions.pose
mp_draw  = mp.solutions.drawing_utils

def get_keypoints(rgb, hands_model, pose_model):
    hand_res = hands_model.process(rgb)
    pose_res = pose_model.process(rgb)

    pose_kp = np.array([[lm.x, lm.y, lm.z, lm.visibility]
                         for lm in pose_res.pose_landmarks.landmark]).flatten() \
              if pose_res.pose_landmarks else np.zeros(33 * 4)

    lh_kp = np.zeros(21 * 3)
    rh_kp = np.zeros(21 * 3)
    if hand_res.multi_hand_landmarks and hand_res.multi_handedness:
        for hl, hd in zip(hand_res.multi_hand_landmarks,
                          hand_res.multi_handedness):
            label = hd.classification[0].label
            kp = np.array([[lm.x, lm.y, lm.z] for lm in hl.landmark]).flatten()
            if label == 'Left':  lh_kp = kp
            else:                rh_kp = kp

    return np.concatenate([pose_kp, lh_kp, rh_kp])

recent_preds = deque(maxlen=10)
sentence     = []
cap = cv2.VideoCapture(0)
print("Camera started. Press Q to quit.")

with mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5) as hands_model, \
     mp_pose.Pose(static_image_mode=False,
                  min_detection_confidence=0.5,
                  min_tracking_confidence=0.5) as pose_model:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hand_res = hands_model.process(rgb)

        if hand_res.multi_hand_landmarks:
            for hl in hand_res.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS,
                    mp_draw.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=3),
                    mp_draw.DrawingSpec(color=(0,180,0), thickness=2))

        kp    = get_keypoints(rgb, hands_model, pose_model)
        probs = model.predict(np.expand_dims(kp, 0), verbose=0)[0]
        pred_idx   = int(np.argmax(probs))
        confidence = float(probs[pred_idx])

        prediction_label = ''
        if confidence > THRESHOLD:
            recent_preds.append(pred_idx)
            if len(recent_preds) >= 5:
                most_common, count = Counter(recent_preds).most_common(1)[0]
                if count >= 4:
                    prediction_label = GESTURES[most_common]
                    if not sentence or sentence[-1] != prediction_label:
                        sentence.append(prediction_label)

        if len(sentence) > 5:
            sentence = sentence[-5:]

        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0,0), (w,70), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        cv2.putText(frame, ' '.join(sentence),
                    (10,48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255,255,255), 2)

        color = (0,255,100) if confidence > THRESHOLD else (120,120,120)
        cv2.putText(frame, f'{GESTURES[pred_idx]}  {confidence*100:.0f}%',
                    (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        for i, (g, p) in enumerate(zip(GESTURES, probs)):
            bar_len = int(p * 120)
            y = 85 + i * 35
            cv2.rectangle(frame, (w-135, y), (w-15, y+22), (40,40,40), -1)
            bar_color = (0,255,0) if i == pred_idx else (0,150,150)
            cv2.rectangle(frame, (w-135, y), (w-135+bar_len, y+22), bar_color, -1)
            cv2.putText(frame, f'{g} {p:.2f}',
                        (w-133, y+16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255,255,255), 1)

        cv2.imshow('Sign Language Detection  |  Q = quit', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
