# V Medithon Project Portfolio

## 🎯 Overview
This repository contains the comprehensive suite of applications and AI models developed for the V-Medithon medical hackathon. It focuses on multi-modal patient assessment involving facial emotion detection, vocal stress analysis, and pain assessment tracking using MLOps methodologies.

## 🚀 Projects Included

### 1. 🏥 Pain Assessment App (`Pain_Assessment_App`)
A full-stack application (frontend + backend) to monitor and record patient pain levels using user-friendly interfaces tied to machine learning logging.
- **Tech Stack**: React, Node.js/Python backend.

### 2. 🤖 Pain Assessment MLOps (`Pain_Assessment_MLOps`)
The ML pipeline backend for the pain assessment model. Tracks experiments, logs model metrics, and artifacts using MLFlow.
- **Tech Stack**: Python, MLflow, scikit-learn, XGBoost.
- **Results** (held-out 20%): pain level accuracy 0.71, pain score R² 0.69 and RMSE 1.18. See [its README](Pain_Assessment_MLOps/README.md).

  ![Pain level confusion matrix](Pain_Assessment_MLOps/confusion_matrix.png)

### 3. 📸 Edge Emotion Detection (`Edge_Emotion_Detection`)
A real-time edge AI solution utilizing the webcam to detect patients' emotional states and facial micro-expressions.
- **Tech Stack**: OpenCV, TensorFlow/PyTorch, EdgeAI.

### 4. 🎙️ Vocal Stress Analysis (`Vocal_Stress_Analysis`)
An audio processing model designed to classify vocal tones and detect underlying patient stress or pain levels from voice recordings.
- **Tech Stack**: Librosa, Transformers/RNNs, Python.

## 💻 How to Run
Each of the sub-projects acts as an independent module. Navigate into the respective directory to find specific launch instructions (e.g., `npm start` for the app frontend, or `python start_server.py` / `mlflow ui` for the MLOps server).
