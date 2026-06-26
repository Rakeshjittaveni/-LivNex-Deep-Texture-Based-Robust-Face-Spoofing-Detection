# LivNex – Face Liveness Detection System

![LivNex Demo](results/demo_real_detection.png)

A real-time **face anti-spoofing / liveness detection** web application built with **Streamlit**, **MediaPipe**, and **PyTorch**.  
It detects whether the face shown to a camera is a **live person** or a **spoof attack** (photo, video replay, or printed mask).

---

## ✨ Features

- 🎥 **Live Webcam Detection** — Real-time liveness verification using eye blink (EAR), texture analysis, and CNN scoring
- 📤 **File Upload Detection** — Upload an image or video to instantly detect Real / Spoof
- 📊 **Texture Metrics** — LBP Entropy, Moiré Pattern Score, Eye Aspect Ratio (EAR), Sharpness
- 🧠 **Deep Texture CNN** — Lightweight convolutional network for surface texture classification
- 🔒 **Multi-Signal Fusion** — Combines blink detection + LBP + FFT Moiré + CNN for robust results
- 💻 **Futuristic HUD UI** — Cyberpunk-themed dashboard with live sparklines, animated logs, and result cards

---

## 🗂️ Project Structure

```
spoofing/
├── app.py                  # Streamlit web application (main entry point)
├── requirements.txt        # Python dependencies
├── background.png          # Background image for the UI
├── glowing_head.png        # Animated head asset for the UI
├── src/
│   ├── __init__.py
│   ├── classifier.py       # Heuristic + CNN fusion classifier
│   ├── feature_extractor.py# LBP, Moiré, Sharpness, ROI extraction
│   └── model.py            # DeepTextureCNN architecture (PyTorch)
└── results/                # Demo screenshots
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/livnex.git
cd livnex
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Requires Python 3.9+**

### 3. Run the App

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 🧪 How Detection Works

| Signal | Method | Real Indicator |
|---|---|---|
| Eye Blink | EAR (Eye Aspect Ratio) via MediaPipe | EAR drops below 0.22 for ≥2 frames |
| Skin Texture | LBP Entropy | Entropy > 2.3 (rough/natural skin) |
| Screen Artifact | FFT Moiré Score | Score < 130 (no screen interference) |
| Image Quality | Laplacian Sharpness | Variance > 15 (in-focus face) |
| Deep Learning | DeepTextureCNN | Softmax probability of "Real" class |

**For static images:** classification is texture-based only (no blink required).  
**For videos / webcam:** blink confirmation is required in addition to texture checks.

---

## 📸 Demo

| Real Face | Spoof Detected |
|---|---|
| ![Real](results/demo_real_detection.png) | ![Spoof](results/demo_spoof_detection.png) |

---

## 🛠️ Tech Stack

- [Streamlit](https://streamlit.io/) — Web UI framework  
- [MediaPipe](https://mediapipe.dev/) — Face Mesh & Face Detection  
- [OpenCV](https://opencv.org/) — Image & video processing  
- [scikit-image](https://scikit-image.org/) — Local Binary Patterns  
- [PyTorch](https://pytorch.org/) — DeepTextureCNN model  

---

## 📄 License

MIT License — free to use and modify.
