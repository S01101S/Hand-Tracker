# Hand-Tracker


Translating American Sign Language to text. . Built with Python, OpenCV, and Machine Learning to process normalized 2D skeletal landmarks


## Overview 


This project is a real time computer vision pipeline designed to translate American Sign Language (ASL) into text using a standard webcam. It was built to solve 2D depth ambiguity and camera framing biases found in live video feeds.

By implementing dynamic spatial normalisation and a rolling temporal buffer, the system bridges the gap between raw machine learning inferences and a low latency grahical user interface.


## Key Features

- **Real Time ML Inference**: Translates 28 distinct ASL gestures at 30+ FPS using a custom trained Scikit-Learn Random Forest classifier.
- **Translation Invariant Pipeline**: Dynamically nomarlises spatial coordinates relative to the wrist origin, making the AI highly resilient to where the hand is positioned on screen.
- **Flicker-Free UI**: Utilises a rolling deque buffer to enfirce majority-voting across frames, eliminating text jitter caused by 2D camera occlusion.
- **Asynchronous Desktop GUI**: Replaces the standard OpenCV display loop with a CustomTkinter interface, featuring dark mode aesthetics, live video embedding and safe hardware toggle controls.
- **Live Skeletal Overlay**: Renders physical joint connections and landmarks dynamically over the user's live video feed using explicit coordinate mapping.


## Tech Stack 
- **Language**: Python 3.10
- **Computer Vision**: MediaPipe, OpenCV
- **Machine Learning**: Scikit-Learn, NumPu, Joblib
- **GUI Framework**: CustomTkinter

## Quick Start

### Preerquisites
- Python 3.10
- Webcam
- pip (Python package manager)


### Installation & Setip

1. **Clone the repository**: 
    ```bash
    git clone https://github.com/S01101S/Hand-Tracker


2. **Install required dependencies**:
    ```bash 
    pip install opencv-python mediapipe scikit-learn numpy customtkinter pillow joblib

3. **Running the app**:
    ```bash 
    python main.py
