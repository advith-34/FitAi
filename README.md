# AI-based Platform for Democratizing Exercises with Live Feedback and Risk Management

## 📌 Overview
FitAI is an end-to-end, real-time computer vision platform designed to democratize exercise form assessment. Using a standard RGB webcam, the system tracks human kinematics, counts repetitions, and assesses postural quality to prevent injury and optimize workout performance without the need for expensive wearable sensors.

## 🏗️ Architecture
The project consists of three main components:
- **Frontend (React.js):** A live workout dashboard with a Webcam feed, skeleton overlay, and gamification (XP) system.
- **Backend (FastAPI):** A real-time WebSocket server that processes video frames, runs MediaPipe pose extraction, and executes PyTorch model inference.
- **ML Pipeline:** A 1D-CNN + BiLSTM for exercise classification (7 classes), and a 1D-CNN + GRU for postural form assessment (Good/Bad).

## 📊 Dataset
The system is trained on the **FitAI Multi-View Dataset** containing **1,042 videos** across 7 exercises (Squat, Pushup, Bicep Curl, Shoulder Press, Side Bend, Bent Over Row, Triceps Extension).
- The raw videos are processed using a custom Video-to-CSV tool extracting 33 3D landmarks into 135-column CSV files.
- **Note:** The dataset (approx. 9GB) is not included in this repository and must be stored locally.

## 🚀 How to Run

### 1. Backend Server
Activate the virtual environment and start the FastAPI server.
- `python -m venv .venv`
- `.\.venv\Scripts\activate`
- `pip install -r backend/requirements.txt`
- `python -m uvicorn backend.main:app --reload --port 8000`

### 2. Frontend Dashboard
Navigate to the frontend folder, install dependencies, and start the React server.
- `cd frontend`
- `npm install`
- `npm run dev`
- Open `http://localhost:5173` in your browser.

## 🧠 Key Features
- **Deterministic Repetition Counting:** Utilizes a Hysteresis Finite State Machine to ignore camera jitter and count reps accurately.
- **Real-time Pose Overlay:** Draws the 33-point MediaPipe skeleton directly on the web UI.
- **Height-Invariant Normalization:** Computes 8 specific joint angles using vector dot-products to ensure the model works for any user height.
- **Risk Management:** Flags bad form (e.g., rounded back during squats) in real-time to prevent injury.