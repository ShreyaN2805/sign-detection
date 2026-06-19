"""
SCRIPT 2 — Train Model
Run with: venv_tf activated
"""

import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
import tensorflow as tf

EXPORT_PATH = 'MP_Data'
MODEL_PATH  = 'sign_model.h5'
LABEL_PATH  = 'label_map.npy'
GESTURES    = ['hello', 'i_love_you', 'ok', 'peace', 'thank_you', 'yes']
INPUT_SIZE  = 258

print("Loading data...")
X, y = [], []
label_map = {g: i for i, g in enumerate(GESTURES)}

for gesture in GESTURES:
    gesture_dir = os.path.join(EXPORT_PATH, gesture)
    if not os.path.isdir(gesture_dir):
        print(f'[SKIP] {gesture_dir} not found')
        continue
    files = [f for f in os.listdir(gesture_dir) if f.endswith('.npy')]
    for f in files:
        kp = np.load(os.path.join(gesture_dir, f))
        if kp.shape == (INPUT_SIZE,):
            X.append(kp)
            y.append(label_map[gesture])
    print(f'  {gesture:12s}: {len(files)} samples')

X = np.array(X)
y_cat = to_categorical(y, num_classes=len(GESTURES))
print(f'\nTotal: {len(X)} samples')

X_train, X_val, y_train, y_val = train_test_split(
    X, y_cat, test_size=0.15, random_state=42, stratify=np.array(y))
print(f'Train: {len(X_train)}   Val: {len(X_val)}')

model = Sequential([
    Dense(512, activation='relu', input_shape=(INPUT_SIZE,)),
    BatchNormalization(), Dropout(0.4),
    Dense(256, activation='relu'),
    BatchNormalization(), Dropout(0.4),
    Dense(128, activation='relu'),
    BatchNormalization(), Dropout(0.3),
    Dense(64, activation='relu'), Dropout(0.3),
    Dense(len(GESTURES), activation='softmax'),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss='categorical_crossentropy',
    metrics=['categorical_accuracy']
)

callbacks = [
    EarlyStopping(monitor='val_categorical_accuracy', patience=25,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10,
                      verbose=1, min_lr=1e-6),
    ModelCheckpoint(MODEL_PATH, monitor='val_categorical_accuracy',
                    save_best_only=True, verbose=1),
]

print("\nTraining...")
model.fit(X_train, y_train, validation_data=(X_val, y_val),
          epochs=300, batch_size=32, callbacks=callbacks, verbose=1)

model.load_weights(MODEL_PATH)
y_pred = np.argmax(model.predict(X_val), axis=1)
y_true = np.argmax(y_val, axis=1)
print(f'\n✓ Accuracy: {accuracy_score(y_true, y_pred)*100:.2f}%')
print(classification_report(y_true, y_pred, target_names=GESTURES))

np.save(LABEL_PATH, label_map)
print(f'Saved: {MODEL_PATH}')
print('Now run: python 3_realtime.py')
