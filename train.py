import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ==============================
# CONFIGURATION
# ==============================
DATA_DIR = "dataset/Train_PNG"  # Folder containing class subfolders (0, 1, 2, ...)
IMG_SIZE = 30

# ==============================
# LOAD DATA
# ==============================
print("📂 Loading images from:", DATA_DIR)
images = []
labels = []

classes = sorted(os.listdir(DATA_DIR))
print(f"🔢 Found {len(classes)} classes.")

for class_id, class_name in enumerate(classes):
    class_path = os.path.join(DATA_DIR, class_name)
    if not os.path.isdir(class_path):
        continue

    for img_file in os.listdir(class_path):
        img_path = os.path.join(class_path, img_file)
        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️ Could not read image: {img_path}")
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        images.append(img)
        labels.append(class_id)

images = np.array(images)
labels = np.array(labels)

print(f"✅ Loaded {len(images)} valid images.")

# ==============================
# SPLIT INTO TRAIN/TEST
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, random_state=42
)

# Normalize image pixels
X_train = X_train / 255.0
X_test = X_test / 255.0

# One-hot encode labels
y_train = to_categorical(y_train, len(classes))
y_test = to_categorical(y_test, len(classes))

# ==============================
# BUILD CNN MODEL
# ==============================
model = Sequential([
    Conv2D(32, (5, 5), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(classes), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# ==============================
# TRAIN MODEL
# ==============================
print("🚀 Training CNN Model...")
history = model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))

# ==============================
# SAVE MODEL
# ==============================
model.save("traffic_sign_model.h5")
print("💾 Model saved as traffic_sign_model.h5")

# ==============================
# PLOT TRAINING RESULTS
# ==============================
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label="Train Acc")
plt.plot(history.history['val_accuracy'], label="Val Acc")
plt.title("Model Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label="Train Loss")
plt.plot(history.history['val_loss'], label="Val Loss")
plt.title("Model Loss")
plt.legend()
plt.show()


