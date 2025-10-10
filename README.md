## Project Overview

This project focuses on creating a model that performs  object detection of common office/desk items using computer vision. The goal is to have trained model that recognizes the object listed from webcam and uploaded image.

### 1. Data Collection

- **Online Data Sourcing**: Collected images from various online sources for 8 object categories:

   - Laptop
   - Monitor
   - Keyboard
   - Mouse
   - Notebook
   - Pen
   - Coffee Mug
   - Water Bottle

- **Custom Photography**: Currently capturing additional images to supplement the dataset
- **Image Extraction**: Processed and extracted objects from background images for better training data

### 2. Data Processing Pipeline

#### Initial Challenges with OpenCV

- **Issue**: Encountered failures when loading certain images using `cv2.imread()`
- **Root Cause**: Images with transparent backgrounds, RGBA formats, and extracted objects without solid backgrounds were incompatible

#### Solution: PIL Integration

- **Resolution**: Implemented PIL (Python Imaging Library) for robust image handling
- **Benefits**:
   - Better support for various image formats (PNG with transparency, RGBA, etc.)
   - Automatic transparency handling by adding white backgrounds
   - More reliable image loading across different file types

####  Image processing pipeline implmented and update

- Utilities to visualize distributions (width / height histograms) and sample side-by-side images to confirm sizes.
- Added letterbox resizing to produce two standardized datasets:
  - CNN dataset: 224x224 (preserve aspect ratio + pad white)
  - YOLO dataset: 640x640 (preserve aspect ratio + pad white)
- Applied CLAHE (histogram equalization) to improve contrast for the CNN dataset.
- Added augmentation pipeline (Albumentations) to expand CNN and YOLO datasets:
  - horizontal flip, brightness/contrast, small rotations, shift/scale/rotate, gaussian blur
  - configurable augmentations per image (default used = 2)
