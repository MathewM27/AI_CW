import streamlit as st
import numpy as np
import cv2
import pickle
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from ultralytics import YOLO
from PIL import Image

# ============================================================
# Page Setup
# ============================================================
st.set_page_config(page_title="AI Model Tester", layout="wide")
st.title("🧠 AI Model Tester")
st.markdown("Test image classification and YOLO models via upload or webcam.")

MODELS_DIR = "models"

# ============================================================
# Cached Model Loader
# ============================================================

@st.cache_resource
def load_models():
    with st.spinner("🚀 Loading models, please wait..."):
        baseline_model = load_model(os.path.join(MODELS_DIR, "baseline_cnn_model .h5"))
        baseline_class_names = np.load(os.path.join(MODELS_DIR, "class_names.npy"), allow_pickle=True)

        transfer_model = load_model(os.path.join(MODELS_DIR, "improved_cnn_model.h5"))
        with open(os.path.join(MODELS_DIR, "class_names.pkl"), "rb") as f:
            transfer_class_names = pickle.load(f)

        yolo_model = YOLO(os.path.join(MODELS_DIR, "yolo_cls_office_goods.pt"))
        try:
            yolo_class_names = np.load(os.path.join(MODELS_DIR, "yolo_class_names.npy"), allow_pickle=True)
        except Exception:
            yolo_class_names = list(yolo_model.names.values())

    
    #clear success message after 1 second

    
    return {
        "Baseline CNN": (baseline_model, baseline_class_names, "cnn"),
        "Transfer Learning CNN": (transfer_model, transfer_class_names, "cnn"),
        "YOLOv8 (Classification)": (yolo_model, yolo_class_names, "yolo")
    }

MODEL_DICT = load_models()

# ============================================================
# Letterbox Resize Function
# ============================================================
def letterbox_resize(image, target_size, fill_color=(114, 114, 114)):
    """
    Resize image with letterboxing to maintain aspect ratio.
    
    Args:
        image: Input image (BGR format)
        target_size: Tuple (width, height) for target size
        fill_color: RGB/BGR color for padding (default gray)
    
    Returns:
        Resized image with letterboxing
    """
    try:
        h, w = image.shape[:2]
        target_w, target_h = target_size
        
        # Calculate scaling factor to fit image within target size
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize image
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        # Create canvas with fill color
        canvas = np.full((target_h, target_w, 3), fill_color, dtype=np.uint8)
        
        # Calculate padding to center the image
        top = (target_h - new_h) // 2
        left = (target_w - new_w) // 2
        
        # Place resized image on canvas
        canvas[top:top+new_h, left:left+new_w] = resized
        
        return canvas
    except Exception as e:
        st.error(f"Letterbox resize failed: {str(e)}")
        # Fallback to standard resize
        return cv2.resize(image, target_size, interpolation=cv2.INTER_LANCZOS4)

# ============================================================
# Enhanced Helper Functions
# ============================================================
def enhance_image(image, enhance_level="medium"):
    """Enhanced preprocessing with multiple strategies."""
    try:
        # Reduce noise while preserving edges
        image = cv2.bilateralFilter(image, 9, 75, 75)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        image = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # Slight sharpening
        if enhance_level in ["medium", "high"]:
            kernel = np.array([[-1,-1,-1],
                              [-1, 9,-1],
                              [-1,-1,-1]])
            image = cv2.filter2D(image, -1, kernel)
        
        # Additional brightness/contrast
        if enhance_level == "high":
            image = cv2.convertScaleAbs(image, alpha=1.1, beta=10)
        
        return image
    except Exception as e:
        st.error(f"Image enhancement failed: {str(e)}")
        return image

def auto_crop_center(image, crop_percent=0.7):
    """Crop to center portion to remove background distractions."""
    try:
        h, w = image.shape[:2]
        crop_h, crop_w = int(h * crop_percent), int(w * crop_percent)
        start_y, start_x = (h - crop_h) // 2, (w - crop_w) // 2
        return image[start_y:start_y+crop_h, start_x:start_x+crop_w]
    except Exception as e:
        st.error(f"Center crop failed: {str(e)}")
        return image

def preprocess_image(frame, target_size=(224, 224), use_pretrained=False, use_letterbox=True):
    """Enhanced preprocessing with letterbox resize and error handling."""
    try:
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Use letterbox resize to maintain aspect ratio
        if use_letterbox:
            img = letterbox_resize(img, target_size)
        else:
            img = cv2.resize(img, target_size, interpolation=cv2.INTER_LANCZOS4)
        
        if use_pretrained:
            img = preprocess_input(img)
        else:
            img = img / 255.0
        return np.expand_dims(img, axis=0)
    except Exception as e:
        st.error(f"Image preprocessing failed: {str(e)}")
        return None

def predict_with_tta(model, frame, classes, use_pretrained=False, num_augmentations=5, target_size=(224, 224)):
    """Test-Time Augmentation with comprehensive error handling and letterboxing."""
    try:
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        predictions = []
        
        for i in range(num_augmentations):
            aug_img = img.copy()
            
            if i > 0:
                # Random brightness adjustment
                brightness = np.random.uniform(0.9, 1.1)
                aug_img = cv2.convertScaleAbs(aug_img, alpha=brightness, beta=0)
                
                # Random slight rotation
                angle = np.random.uniform(-5, 5)
                h, w = aug_img.shape[:2]
                M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
                aug_img = cv2.warpAffine(aug_img, M, (w, h))
            
            # Resize with letterboxing
            aug_img = letterbox_resize(aug_img, target_size)
            
            if use_pretrained:
                aug_img = preprocess_input(aug_img)
            else:
                aug_img = aug_img / 255.0
            
            pred = model.predict(np.expand_dims(aug_img, axis=0), verbose=0)
            predictions.append(pred)
        
        # Average predictions
        avg_pred = np.mean(predictions, axis=0)
        
        # Validate prediction shape
        if avg_pred.size == 0 or len(classes) == 0:
            return None, None
        
        pred_idx = np.argmax(avg_pred)
        
        # Check if index is valid
        if pred_idx >= len(classes):
            return None, None
        
        confidence = float(np.max(avg_pred))
        label = classes[pred_idx]
        return label, confidence
        
    except Exception as e:
        st.error(f"Prediction error (TTA): {str(e)}")
        return None, None

def predict_image(model, frame, classes, use_pretrained=False, use_tta=False, target_size=(224, 224)):
    """Predict with optional Test-Time Augmentation and error handling."""
    try:
        if use_tta:
            return predict_with_tta(model, frame, classes, use_pretrained, target_size=target_size)
        
        img = preprocess_image(frame, target_size=target_size, use_pretrained=use_pretrained, use_letterbox=True)
        if img is None:
            return None, None
        
        pred = model.predict(img, verbose=0)
        
        # Validate prediction
        if pred.size == 0 or len(classes) == 0:
            return None, None
        
        pred_idx = np.argmax(pred)
        
        # Check if index is valid
        if pred_idx >= len(classes):
            return None, None
        
        confidence = float(np.max(pred))
        label = classes[pred_idx]
        return label, confidence
        
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None, None

def predict_yolo(yolo_model, frame, class_names):
    """Handle YOLO classification models with letterbox resize and error handling."""
    try:
        # Apply letterbox resize for YOLO (640x640)
        frame_resized = letterbox_resize(frame, (640, 640))
        
        results = yolo_model.predict(frame_resized, imgsz=640, verbose=False)
        if not results:
            return None, None
        
        r = results[0]
        if hasattr(r, "probs") and r.probs is not None:
            cls_id = int(r.probs.top1)
            
            # Validate class index
            if cls_id >= len(class_names):
                return None, None
            
            conf = float(r.probs.top1conf)
            label = class_names[cls_id]
            return label, conf
        return None, None
        
    except Exception as e:
        st.error(f"YOLO prediction error: {str(e)}")
        return None, None

# ============================================================
# Sidebar Options
# ============================================================
st.sidebar.header("⚙️ Configuration")
model_name = st.sidebar.selectbox("Select Model", list(MODEL_DICT.keys()))
input_mode = st.sidebar.radio("Input Mode", ["Upload Image", "Use Webcam"])

# Advanced options ONLY for webcam mode
if input_mode == "Use Webcam":
    st.sidebar.markdown("### 📷 Webcam Enhancement")
    enhancement_level = st.sidebar.select_slider(
        "Enhancement Level",
        options=["low", "medium", "high"],
        value="medium"
    )
    use_center_crop = st.sidebar.checkbox("Center Crop (removes background)", value=True)
    use_tta = st.sidebar.checkbox("Test-Time Augmentation (slower but more accurate)", value=False)
    show_processed = st.sidebar.checkbox("Show Processed Image", value=True)
else:
    # No enhancement options for upload mode
    enhancement_level = "medium"
    use_center_crop = False
    use_tta = False
    show_processed = False

model, class_names, model_type = MODEL_DICT[model_name]

# Determine target size based on model type
target_size = (640, 640) if model_type == "yolo" else (224, 224)

# ============================================================
# Upload Mode - Compact Layout
# ============================================================
if input_mode == "Upload Image":
    # Hide file uploader label and use custom styling
    uploaded_file = st.file_uploader("📤 Upload an image", type=["jpg", "jpeg", "png"], label_visibility="collapsed", key="upload_input")
    

    if uploaded_file:
        # Clear button at the top
        
        image = np.array(Image.open(uploaded_file))
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        image_bgr = enhance_image(image_bgr, enhancement_level)

        # Compact side-by-side layout
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### 📷 Original Image")
            st.image(image, use_container_width=True)
            
            
            

        with col2:
            st.markdown("#### 🔍 Prediction Result")
            
            # Predict
            if model_type == "cnn":
                label, conf = predict_image(model, image_bgr, class_names, target_size=target_size)
            elif model_type == "yolo":
                label, conf = predict_yolo(model, image_bgr, class_names)
            else:  # Transfer Learning CNN
                label, conf = predict_image(model, image_bgr, class_names, use_pretrained=True, target_size=target_size)

            if label is None or conf is None:
                st.error("🤷 **Not Sure** - Unable to make a prediction")
                st.info("Try: Better lighting, clearer focus, or different angle")
            else:
                st.markdown(f"### ✅ `{label}`")
                st.progress(conf)
                st.markdown(f"**Confidence:** {conf*100:.2f}%")
                
                if conf > 0.8:
                    st.success("🎯 High confidence")
                elif conf > 0.5:
                    st.info("💡 Moderate confidence")
                else:
                    st.warning("⚠️ Low confidence")

# ============================================================
# Webcam Mode - Compact Layout
# ============================================================
elif input_mode == "Use Webcam":
    # Check if we have a captured image in session state
    if 'captured_image' not in st.session_state:
        st.session_state.captured_image = None
    
    # Show camera only if no image is captured
    if st.session_state.captured_image is None:
        st.markdown("### 📸 Capture from Webcam")
        cam_image = st.camera_input(
            "Take a photo", 
            label_visibility="collapsed",
            key=f"camera_{st.session_state.get('camera_counter', 0)}"
        )
        
        if cam_image:
            # Store the image in session state
            st.session_state.captured_image = np.array(Image.open(cam_image))
            st.rerun()
    else:
        # Image has been captured, show clear button and results
        if st.button("🔄 Clear and Take Another Photo", type="primary"):
            st.session_state.captured_image = None
            st.session_state.camera_counter = st.session_state.get('camera_counter', 0) + 1
            st.rerun()
        
        frame = st.session_state.captured_image
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        # Apply center crop if enabled
        if use_center_crop:
            frame_bgr = auto_crop_center(frame_bgr, crop_percent=0.7)
        
        # Apply enhanced preprocessing
        frame_processed = enhance_image(frame_bgr, enhancement_level)

        # Compact two-column layout
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### 📷 Captured Image")
            st.image(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
            
            if show_processed:
                st.markdown("#### 🔧 After Enhancement")
                st.image(cv2.cvtColor(frame_processed, cv2.COLOR_BGR2RGB), use_container_width=True)
            
            # Show letterboxed version
            st.markdown(f"#### 📐 Letterboxed ({target_size[0]}x{target_size[1]})")
            letterboxed = letterbox_resize(frame_processed, target_size)
            st.image(cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB), use_container_width=True)
        
        with col2:
            st.markdown("#### 🔍 Prediction Result")
            
            with st.spinner("🔍 Analyzing..."):
                if model_type == "cnn":
                    label, conf = predict_image(model, frame_processed, class_names, 
                                              use_tta=use_tta, target_size=target_size)
                elif model_type == "yolo":
                    label, conf = predict_yolo(model, frame_processed, class_names)
                else:
                    label, conf = predict_image(model, frame_processed, class_names, 
                                              use_pretrained=True, use_tta=use_tta, target_size=target_size)

            if label is None or conf is None:
                st.error("🤷 **Not Sure** - Unable to make a prediction")
                st.info("**Suggestions:**")
                st.markdown("""
                - Improve lighting (brighter, more even)
                - Get closer to the object
                - Remove background clutter
                - Ensure camera is focused
                - Try different enhancement level
                """)
            else:
                st.markdown(f"### ✅ `{label}`")
                st.progress(conf)
                st.markdown(f"**Confidence:** {conf*100:.2f}%")
                
                if conf > 0.8:
                    st.success("🎯 High confidence prediction")
                elif conf > 0.5:
                    st.info("💡 Moderate confidence - try adjusting lighting or angle")
                else:
                    st.warning("⚠️ Low confidence - consider retaking with better conditions")

# ============================================================
# Footer
# ============================================================
st.markdown("""
---
### 💡 AI Robotics Coursework 1


**Group Members:**
- Ameerah Manjoo
- Pauline Mtallo
- Mathews Mwangi

""")