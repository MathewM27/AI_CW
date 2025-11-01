# Office Goods Classification & Detection

This project classifies and detects office items (monitor, keyboard, mouse, laptop, notebook, pen, water bottle, coffee mug) using Baseline CNN, Transfer Learning CNN, and YOLOv8.

---

![Model running](model_performance/Model_Image.png)

## 📦 Main Libraries Used

- **numpy**
- **pandas**
- **matplotlib**
- **seaborn**
- **opencv-python**
- **Pillow**
- **scikit-image**
- **albumentations**
- **tensorflow / keras**
- **ultralytics** (YOLOv8)
- **ipywidgets**
- **streamlit**

---

## 🚀 How to Run

### 1. Install Requirements

```bash
pip install numpy pandas matplotlib seaborn opencv-python pillow scikit-image albumentations tensorflow ultralytics streamlit ipywidgets

```

### 2. Prepare Dataset

- Place your images in `data/images/<class_name>/`.
- Run the notebook (`cw.ipynb`) to preprocess, augment, and train models.

### 3. Train Models

- Run `cw.ipynb` step-by-step to:
   - Balance and augment dataset
   - Train Baseline CNN and Transfer Learning CNN
   - Train YOLOv8 classifier

### 4. Run Streamlit App

```bash
streamlit run model_tester.py

```

- This launches a web interface for uploading images and testing all three models.

---

## 🧪 Test Models

- Use `model_tester.py` (Streamlit app) to:
   - Upload an image
   - See predictions from Baseline CNN, Transfer Learning CNN, and YOLOv8 side-by-side

---

## 📁 Files

- `cw.ipynb` — Main notebook for training and evaluation
- `model_tester.py` — Streamlit app for interactive model testing
- `models/` — Saved models and class names
- `data/` — Dataset and processed images

---

## 💡 Notes

- Make sure all required models (`.h5` for CNNs, `.pt` for YOLO) and class name files (`.npy`) are present in the `models/` folder.
- For best results, run on a machine with GPU support for TensorFlow and YOLO.

---