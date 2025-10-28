# model_tester.py

import streamlit as st
from PIL import Image, ImageOps
import numpy as np
from tensorflow.keras.models import load_model
import torch
import tensorflow as tf
from ultralytics import YOLO
import pickle

st.set_page_config(page_title="Model Tester", layout="wide")
st.title("🖼️ Image Classification Tester")

# -------------------------------
# Load Models (cached)
# -------------------------------
@st.cache_resource
def load_models():
    baseline_model = load_model('models/baseline_cnn_model.h5')
    baseline_class_names = np.load('models/class_names.npy', allow_pickle=True)

    transfer_model = load_model('models/improved_cnn_model.h5')
    with open('models/class_names.pkl', 'rb') as f:
        transfer_class_names = pickle.load(f)

    yolo_model = YOLO('models/yolo_cls_office_goods.pt')
    try:
        yolo_class_names = np.load('models/yolo_class_names.npy', allow_pickle=True)
    except:
        yolo_class_names = list(yolo_model.names.values())

    return {
        "Baseline CNN": (baseline_model, baseline_class_names, "cnn"),
        "Transfer Learning CNN": (transfer_model, transfer_class_names, "cnn"),
        "YOLOv8 (Classification)": (yolo_model, yolo_class_names, "yolo")
    }

MODEL_DICT = load_models()

# -------------------------------
# Sidebar Options
# -------------------------------
model_name = st.sidebar.selectbox("Select Model", list(MODEL_DICT.keys()))
input_method = st.sidebar.radio("Input Method", ["Upload Image", "Live Webcam"])

model, class_names, model_type = MODEL_DICT[model_name]
class_names = list(class_names)

# -------------------------------
# Letterbox resize helper
# -------------------------------
def letterbox_resize(img, target_size=(224, 224)):
    """Resize image with padding (maintains aspect ratio)."""
    img = img.convert("RGB")
    old_size = img.size
    ratio = min(target_size[0]/old_size[0], target_size[1]/old_size[1])
    new_size = (int(old_size[0]*ratio), int(old_size[1]*ratio))
    img = img.resize(new_size, Image.Resampling.LANCZOS)
    
    new_img = Image.new("RGB", target_size, (255, 255, 255))
    paste_x = (target_size[0] - new_size[0]) // 2
    paste_y = (target_size[1] - new_size[1]) // 2
    new_img.paste(img, (paste_x, paste_y))
    return new_img

# -------------------------------
# CNN prediction with correct preprocessing
# -------------------------------
def predict_cnn(img, target_size=(224, 224)):
    img_resized = letterbox_resize(img, target_size)
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array, verbose=0)
    class_idx = int(np.argmax(pred))
    confidence = float(np.max(pred))

    if class_idx >= len(class_names):
        return "Unknown", confidence
    return class_names[class_idx], confidence, img_resized

# -------------------------------
# YOLOv8 classification
# -------------------------------
def predict_yolo(img, target_size=(224, 224)):
    img_resized = letterbox_resize(img, target_size)
    img_np = np.array(img_resized)

    results = model.predict(img_np, imgsz=target_size[0], verbose=False)
    if len(results) > 0 and hasattr(results[0], 'probs') and results[0].probs is not None:
        class_idx = int(results[0].probs.top1)
        confidence = float(results[0].probs.top1conf)
        class_name = class_names[class_idx] if class_idx < len(class_names) else "Unknown"
        return img_resized, f"{class_name} ({confidence:.2f})"
    else:
        return img_resized, "⚠️ No classification result detected."

# -------------------------------
# Input handling
# -------------------------------
if input_method == "Upload Image":
    uploaded_file = st.file_uploader("Upload an image", type=['png', 'jpg', 'jpeg'])
    if uploaded_file:
        img = Image.open(uploaded_file).convert("RGB")
        preview_img = img.copy()
        preview_img.thumbnail((400, 400), Image.Resampling.LANCZOS)
        st.image(preview_img, caption="📸 Uploaded Image (Preview)")

        if st.button("Predict"):
            if model_type == "cnn":
                predicted_class, confidence, resized_img = predict_cnn(img)
                st.image(resized_img, caption="🔍 Resized for Model", use_container_width=False)
                st.success(f"Prediction: {predicted_class} ({confidence:.2f})")
            else:
                img_pred, msg = predict_yolo(img)
                col1, col2 = st.columns(2)
                with col1:
                    st.image(preview_img, caption="Original (Preview)")
                with col2:
                    st.image(img_pred, caption="Letterboxed (Model Input)")
                st.success(msg)

else:
    uploaded_image = st.camera_input("Use Webcam")
    if uploaded_image:
        img = Image.open(uploaded_image).convert("RGB")
        st.image(img, caption="Webcam Frame", use_container_width=True)
        if st.button("Predict Webcam Frame"):
            if model_type == "cnn":
                predicted_class, confidence, resized_img = predict_cnn(img)
                st.image(resized_img, caption="Model Input")
                st.success(f"Prediction: {predicted_class} ({confidence:.2f})")
            else:
                img_pred, msg = predict_yolo(img)
                st.image(img_pred, caption="YOLO Input")
                st.success(msg)

# -------------------------------
# System Info
# -------------------------------
st.sidebar.markdown("---")
st.sidebar.write("**🧩 System Info**")
st.sidebar.write(f"TensorFlow Device: {tf.config.list_physical_devices('GPU') or 'CPU only'}")
st.sidebar.write(f"YOLO Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.markdown("💡 Uses letterbox resizing to preserve aspect ratio for accurate predictions.")
st.markdown("💡 Supported models: Baseline CNN, Transfer Learning CNN, YOLOv8 Classification")
