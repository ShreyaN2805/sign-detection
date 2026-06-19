"""
SCRIPT 1 — Extract Keypoints from Images
Run with: venv_mp activated
"""

import cv2
import numpy as np
import os
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_pose  = mp.solutions.pose

DATASET_PATH = os.path.join('datasets', 'sign_language')
EXPORT_PATH  = 'MP_Data'
GESTURES     = ['hello', 'i_love_you', 'ok', 'peace', 'thank_you', 'yes']
IMG_EXTS     = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

os.makedirs(EXPORT_PATH, exist_ok=True)

def extract_from_image(image_path, hands_model, pose_model):
    image = cv2.imread(image_path)
    if image is None:
        return None
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    hand_results = hands_model.process(rgb)
    pose_results = pose_model.process(rgb)

    pose_kp = np.array([[lm.x, lm.y, lm.z, lm.visibility]
                         for lm in pose_results.pose_landmarks.landmark]).flatten() \
              if pose_results.pose_landmarks else np.zeros(33 * 4)

    lh_kp = np.zeros(21 * 3)
    rh_kp = np.zeros(21 * 3)
    if hand_results.multi_hand_landmarks and hand_results.multi_handedness:
        for hl, hd in zip(hand_results.multi_hand_landmarks,
                          hand_results.multi_handedness):
            label = hd.classification[0].label
            kp = np.array([[lm.x, lm.y, lm.z] for lm in hl.landmark]).flatten()
            if label == 'Left':
                lh_kp = kp
            else:
                rh_kp = kp

    return np.concatenate([pose_kp, lh_kp, rh_kp])  # 258 values

print("Starting keypoint extraction...")
print("=" * 50)

with mp_hands.Hands(static_image_mode=True, max_num_hands=2,
                    min_detection_confidence=0.3) as hands_model, \
     mp_pose.Pose(static_image_mode=True,
                  min_detection_confidence=0.3) as pose_model:

    for gesture in GESTURES:
        gesture_dir = os.path.join(DATASET_PATH, gesture)
        if not os.path.isdir(gesture_dir):
            print(f'[SKIP] Not found: {gesture_dir}')
            continue

        all_images = sorted([
            os.path.join(gesture_dir, f) for f in os.listdir(gesture_dir)
            if os.path.splitext(f)[1].lower() in IMG_EXTS
        ])

        save_dir = os.path.join(EXPORT_PATH, gesture)
        os.makedirs(save_dir, exist_ok=True)

        saved, skipped = 0, 0
        for idx, img_path in enumerate(all_images):
            kp = extract_from_image(img_path, hands_model, pose_model)
            if kp is None:
                skipped += 1
                continue
            np.save(os.path.join(save_dir, str(idx)), kp)
            saved += 1

        print(f'[OK] {gesture:12s}: {saved} saved, {skipped} skipped')

print("=" * 50)
print("Done! Now activate venv_tf and run: python 2_train_model.py")
