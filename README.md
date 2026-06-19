# ✋ Sign Language Gesture Detection

A real-time sign language gesture recognition system using **MediaPipe** for hand keypoint extraction and a **Deep Neural Network** for gesture classification.

## 🎯 Gestures Detected
| Gesture | Label |
|---|---|
| Hello | `hello` |
| I Love You | `i_love_you` |
| OK | `ok` |
| Peace | `peace` |
| Thank You | `thank_you` |
| Yes | `yes` |

## 🛠️ Tech Stack
- Python 3.11
- MediaPipe 0.10.9 — hand & pose keypoint extraction
- TensorFlow CPU 2.13.0 — gesture classification model
- OpenCV — webcam feed & UI overlay
- NumPy, Scikit-learn

## 📁 Project Structure
```
sign-detection/
├── datasets/
│   └── sign_language/       ← training images per gesture
│       ├── hello/
│       ├── i_love_you/
│       ├── ok/
│       ├── peace/
│       ├── thank_you/
│       └── yes/
├── MP_Data/                 ← extracted keypoints (.npy files)
├── venv_mp/                 ← mediapipe environment (not uploaded)
├── venv_tf/                 ← tensorflow environment (not uploaded)
├── 1_extract_keypoints.py   ← Step 1: extract keypoints from images
├── 2_train_model.py         ← Step 2: train the model
├── 3_realtime.py            ← Step 3: live webcam detection
├── sign_model.h5            ← trained model weights
├── label_map.npy            ← gesture label mapping
└── README.md
```

## ⚙️ Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/sign-detection.git
cd sign-detection
```

### 2. Create two virtual environments

**Environment 1 — for keypoint extraction (MediaPipe):**
```bash
py -3.11 -m venv venv_mp
venv_mp\Scripts\activate
pip install mediapipe==0.10.9 opencv-python numpy
```

**Environment 2 — for training and detection (TensorFlow):**
```bash
py -3.11 -m venv venv_tf
venv_tf\Scripts\activate
pip install tensorflow-cpu==2.13.0 numpy==1.24.3 scikit-learn mediapipe==0.10.9 opencv-python
```

### 3. Add your dataset
Place gesture images inside `datasets/sign_language/<gesture_name>/`

### 4. Extract keypoints
```bash
venv_mp\Scripts\activate
python 1_extract_keypoints.py
```

### 5. Train the model
```bash
venv_tf\Scripts\activate
python 2_train_model.py
```

### 6. Run live detection
```bash
venv_tf\Scripts\activate
python 3_realtime.py
```
Press **Q** to quit the camera window.

## 🚀 Daily Use (after setup)
```bash
venv_tf\Scripts\activate
python 3_realtime.py
```

## 📊 How It Works
1. **MediaPipe** extracts 258 keypoint values per frame (33 pose + 21 left hand + 21 right hand landmarks)
2. The **Dense Neural Network** classifies these keypoints into one of 6 gestures
3. **Majority voting** over last 10 predictions smooths out flickering results
4. Only predictions above **80% confidence** are displayed

## 👩‍💻 Author
Shreya Nigam — [GitHub](https://github.com/ShreyaN2805)
