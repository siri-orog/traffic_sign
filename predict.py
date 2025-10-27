import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# -------------------------------
# Step 1: Load the trained model
# -------------------------------
MODEL_PATH = "traffic_sign_model.h5"

print("📥 Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!\n")

# -------------------------------
# Step 2: Define class labels and meanings
# -------------------------------
class_info = {
    0: ("Speed limit (20km/h)", "You must not drive faster than 20 km/h."),
    1: ("Speed limit (30km/h)", "You must not drive faster than 30 km/h."),
    2: ("Speed limit (50km/h)", "You must not drive faster than 50 km/h."),
    3: ("Speed limit (60km/h)", "You must not drive faster than 60 km/h."),
    4: ("Speed limit (70km/h)", "You must not drive faster than 70 km/h."),
    5: ("Speed limit (80km/h)", "You must not drive faster than 80 km/h."),
    6: ("End of speed limit (80km/h)", "The 80 km/h speed limit no longer applies."),
    7: ("Speed limit (100km/h)", "You must not drive faster than 100 km/h."),
    8: ("Speed limit (120km/h)", "You must not drive faster than 120 km/h."),
    9: ("No passing", "Overtaking other vehicles is not allowed."),
    10: ("No passing for heavy vehicles", "Trucks over 3.5 tons may not overtake."),
    11: ("Right-of-way at the next intersection", "You have the right-of-way at the next intersection."),
    12: ("Priority road", "This road has the right-of-way."),
    13: ("Yield", "Slow down and give way to traffic."),
    14: ("Stop", "You must come to a complete stop before proceeding."),
    15: ("No vehicles", "All motor vehicles are prohibited."),
    16: ("No heavy vehicles", "Vehicles over 3.5 tons are not allowed."),
    17: ("No entry", "Do not enter this road."),
    18: ("General caution", "Drive carefully — potential hazards ahead."),
    19: ("Left curve", "Dangerous curve to the left."),
    20: ("Right curve", "Dangerous curve to the right."),
    21: ("Double curve", "First left, then right curve ahead."),
    22: ("Bumpy road", "Uneven road surface ahead."),
    23: ("Slippery road", "Road may be slippery when wet."),
    24: ("Road narrows on right", "The road becomes narrower on the right side."),
    25: ("Road work", "Construction work ahead."),
    26: ("Traffic signals ahead", "Traffic lights are ahead — be prepared to stop."),
    27: ("Pedestrian crossing", "Pedestrian crossing ahead."),
    28: ("Children crossing", "School zone or children crossing ahead."),
    29: ("Bicycles crossing", "Watch out for cyclists crossing."),
    30: ("Beware of ice/snow", "Slippery due to ice or snow."),
    31: ("Wild animals crossing", "Watch for animals crossing the road."),
    32: ("End of all speed limits", "End of all previous restrictions."),
    33: ("Turn right ahead", "You must turn right ahead."),
    34: ("Turn left ahead", "You must turn left ahead."),
    35: ("Ahead only", "Continue straight only."),
    36: ("Go straight or right", "You can go straight or turn right."),
    37: ("Go straight or left", "You can go straight or turn left."),
    38: ("Keep right", "Stay to the right side."),
    39: ("Keep left", "Stay to the left side."),
    40: ("Roundabout mandatory", "You must follow the roundabout direction."),
    41: ("End of no passing", "Passing is allowed again."),
    42: ("End of no passing for heavy vehicles", "Trucks can overtake again."),
}

# -------------------------------
# Step 3: Load and preprocess image
# -------------------------------
IMG_SIZE = 30  # same as in training
img_path = input("📸 Enter the image path (e.g., data/train/00000/00000_00000.png): ").strip()

if not os.path.exists(img_path):
    print("❌ Image not found! Check your path.")
    exit()

img = cv2.imread(img_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img_array = np.expand_dims(resized, axis=0)

# -------------------------------
# Step 4: Predict
# -------------------------------
pred = model.predict(img_array)
predicted_class = np.argmax(pred)
confidence = np.max(pred)

# -------------------------------
# Step 5: Show result
# -------------------------------
name, meaning = class_info.get(predicted_class, ("Unknown", "No description available."))

print(f"\n✅ Prediction Result:")
print(f"   Class ID       : {predicted_class}")
print(f"   Sign Name      : {name}")
print(f"   Meaning        : {meaning}")
print(f"   Confidence     : {confidence:.2f}\n")

# -------------------------------
# Step 6: Display the image
# -------------------------------
plt.imshow(img)
plt.axis('off')
plt.title(f"{name}\nMeaning: {meaning}\nConfidence: {confidence:.2f}")
plt.show()


