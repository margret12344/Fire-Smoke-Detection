# Fire & Smoke Detection System

An AI-powered real-time object detection system that detects **Fire** and **Smoke** in images, videos, and live camera streams using a custom-trained YOLOv8s model.

## Project Overview

Fire and smoke detection is an important application of Computer Vision for early fire identification and monitoring.

This project uses the YOLOv8 object detection architecture to identify fire and smoke, draw bounding boxes around detected objects, and provide detection statistics through an interactive Streamlit web application.

## Features

- **Image Detection:** Upload an image and detect fire and smoke.
- **Video Detection:** Process uploaded videos frame by frame and generate an annotated output video.
- **Live Camera Detection:** Detect fire and smoke through a live webcam stream.
- **Detection Statistics:** Display fire and smoke counts and video/camera processing statistics.
- **Adjustable Confidence Threshold:** Control the minimum confidence required for detections.
- **Annotated Results:** Display bounding boxes around detected objects.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLOv8s | Object detection model |
| Ultralytics | YOLO implementation and inference |
| OpenCV | Image and video processing |
| Streamlit | Web application interface |
| Streamlit-WebRTC | Live camera streaming |
| PyAV | Video frame handling |
| NumPy | Numerical and image array operations |

## Model Information

- **Architecture:** YOLOv8s
- **Task:** Object Detection
- **Pretrained Weights:** YOLOv8s
- **Training Approach:** Transfer Learning
- **Input Image Size:** 640 × 640
- **Maximum Epochs:** 100
- **Batch Size:** 16
- **Optimizer:** SGD
- **Classes:**
  - `0`: Fire
  - `1`: Smoke

### Validation Results

The following metrics were obtained during model validation:

| Metric | Result |
|---|---:|
| Precision | 72.0% |
| Recall | 65.9% |
| mAP50 | 72.7% |
| mAP50-95 | 49.9% |

*These are validation results, not independent test-set results.*

## Project Structure

```text
Fire-Smoke-Detection/
│
├── Notebook/
│   └── Model training notebook
│
├── models/
│   └── best.pt
│
├── app.py
├── detector.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset

The project uses the Fire-Smoke object detection dataset from Roboflow.

- Total images: 4,000
- Training images: 3,202
- Validation images: 403
- Testing images: 395
- Classes: Fire and Smoke

Dataset source:

[Fire-Smoke Dataset – Roboflow Universe](https://universe.roboflow.com/object-detection-yxxz2/fire-smoke-zjqzo/dataset/1)

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/margret12344/Fire-Smoke-Detection.git
```

### 2. Navigate to the Project Directory

```bash
cd Fire-Smoke-Detection
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## How to Use

1. Launch the Streamlit application.
2. Select one of the available detection modes:
   - Image Detection
   - Video Detection
   - Live Camera Detection
3. Upload an image or video, or enable camera access.
4. Adjust the confidence threshold if needed.
5. View the annotated results and detection statistics.

## Important Notes

- The trained model is stored in `models/best.pt`.
- Live camera access requires browser permission.
- Camera access on deployed websites generally requires HTTPS.
- Detection statistics for videos and live streams count detections across processed frames. They do not represent unique real-world fire or smoke incidents.
- This project is an experimental computer vision system and should not replace certified fire detection and safety equipment.

## Future Improvements

- Improve smoke detection performance.
- Evaluate the final model on an independent test set.
- Optimize inference speed for real-time applications.
- Explore deployment on edge devices.
- Add alert and notification functionality.

---

**Developed as a Computer Vision project using YOLOv8 and Python.**