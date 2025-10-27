import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2

# -------------------------------
# Load Model
# -------------------------------
MODEL_PATH = "traffic_sign_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# -------------------------------
# Define label names and meanings
# -------------------------------
class_labels = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 metric tons",
    11: "Right-of-way at intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 metric tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing for vehicles over 3.5 metric tons"
}

# -------------------------------
# Streamlit App UI
# -------------------------------
st.set_page_config(page_title="Traffic Sign Recognition", layout="centered")

st.title("🚦 Traffic Sign Recognition System")
st.write("Upload a traffic sign image and see its meaning!")

uploaded_file = st.file_uploader("Choose an image (PNG, JPG)...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Convert image to model input
    img = np.array(image)
    img = cv2.resize(img, (30, 30))  # match training size
    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    # Get meaning
    meaning = class_labels.get(class_index, "Unknown sign")

    # Display result
    st.subheader("🔍 Prediction Result")
    st.markdown(f"**Predicted Sign:** {meaning}")
    st.markdown(f"**Confidence:** {confidence*100:.2f}%")

else:
    st.info("👆 Please upload a traffic sign image to start prediction.")
