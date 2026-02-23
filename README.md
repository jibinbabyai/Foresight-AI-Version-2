# 🔍 Foresight AI v2.0 — Missing Person Detection System

> **End-to-End Computer Vision · Streamlit Web Application · Continuous Development & Iterative Improvement**

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.12-green?style=flat-square&logo=opencv)
![Streamlit](https://img.shields.io/badge/Streamlit-1.51.0-red?style=flat-square&logo=streamlit)
![face_recognition](https://img.shields.io/badge/face__recognition-1.3.0-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

---

## 🧠 Overview

**Foresight AI v2.0** is an **iteratively developed**, fully **offline** Computer Vision web application that detects missing persons in CCTV footage using deep learning face recognition.

This version represents a **complete architectural evolution** from v1.0 — the desktop GUI (CustomTkinter) has been fully replaced with a modern **Streamlit web application**, reflecting the continuous development and systematic upgrading philosophy behind this project. The core AI pipeline has also been hardened with improved codec handling, completion monitoring, and better thread safety.

> 💡 This project is built entirely using **Prompt Engineering** as an **end-to-end AI development** methodology — from problem definition and model integration to UI design, testing, and iterative improvement.

---

## 🚀 What's New in v2.0 (vs v1.0)

| Area | v1.0 | v2.0 |
|---|---|---|
| **UI Framework** | CustomTkinter (desktop) | **Streamlit (web app)** |
| **State Management** | Python class attributes | `st.session_state` + `SharedState` |
| **File Input** | OS `filedialog` picker | `st.file_uploader` (browser-based) |
| **Video Playback** | Not available | Inline `st.video()` in results |
| **Report Viewing** | `os.startfile()` | Inline `st.text_area()` viewer |
| **Navigation** | Stack push/pop | Page router via `session_state` |
| **Video Codec** | Hardcoded XVID | **Multi-codec fallback (avc1→mp4v→XVID→MJPG)** |
| **Error Resilience** | Basic | **Clip-write error recovery + completion ratio check** |
| **OpenCV** | 4.6.0.66 | **4.12.0.88** |
| **Pillow** | 10.1.0 | **12.0.0** |
| **pandas** | 2.1.4 | **2.3.3** |

---

## ✨ Core Features

| Feature | Description |
|---|---|
| 🧬 **Deep Learning Face Recognition** | ResNet-based 128-dim face embeddings via `dlib` + `face_recognition` |
| 🎭 **Heuristic Mask Detection** | Grayscale standard-deviation analysis on the detected face region |
| ⚡ **Optimized Video Processing** | Configurable frame skipping + FFmpeg clip extraction |
| 🎛️ **Real-Time Controls** | Pause / Resume / Stop via `threading.Event` signals |
| 📊 **Automated Reporting** | Auto-generated `.txt` & pandas `.csv` reports with timestamps & confidence scores |
| 🗂️ **Task-Based Organization** | Each investigation is a self-contained folder with 5 structured subdirectories |
| 🌐 **Web-Based UI** | Browser-accessible Streamlit interface — no desktop installation needed |
| 🎬 **Inline Video Playback** | View detected clips directly in the browser via `st.video()` |
| 🔒 **Fully Offline** | Zero internet or cloud dependency |

---

## 🏗️ Architecture

```
Foresight-AI/
│
├── main.py                # Streamlit web app — page router, shared state, all UI screens
├── detection.py           # Core AI engine — face recognition, mask detection, clip recording
├── video_processing.py    # FFmpeg wrapper — frame extraction, video clip creation
├── database.py            # In-memory detection store + .txt/.csv report generation
├── config.py              # Centralized config manager (dot-notation access, YAML override)
│
├── .streamlit/
│   └── config.toml        # Dark theme: primaryColor="#00ff88", bg="#0e1117"
│
├── requirements.txt        # Pinned dependencies
├── temp_uploads/           # Temporary storage for browser-uploaded files
│
└── tasks/                  # Auto-generated per investigation
    └── {TaskName}/
        ├── detected_faces/
        ├── reports/
        ├── temp/
        ├── reference_image/
        └── cctv_footage/
```

---

## 🔬 AI Pipeline

```
Reference Images (1–4 photos)
        ↓
[face_recognition] → 128-dim ResNet face embeddings
        ↓
Uploaded CCTV Video → Saved to temp_uploads/ → Copied to task/cctv_footage/
        ↓
OpenCV VideoCapture → Frame-by-Frame (every Nth frame)
        ↓
[face_recognition] → face_locations() + face_encodings()
        ↓
Euclidean distance comparison vs. reference encodings
        ↓
MATCH FOUND → Mask Detection (grayscale std-dev) → Save crop
        ↓
Multi-codec clip recording (avc1 → mp4v → XVID → MJPG fallback)
        ↓
SharedState callbacks → Streamlit UI auto-rerun every 0.5s
        ↓
Auto-generate .txt + .csv reports on completion
```

---

## 🔑 Key Engineering Decisions

### 1. `SharedState` for Thread-Safe UI Updates
Streamlit re-renders the entire page on each interaction. A `SharedState` object is used as a thread-safe bridge between the background detection thread and the Streamlit UI polling loop:

```python
class SharedState:
    progress: float      # 0.0 → 1.0
    latest_frame: ndarray
    match_count: int
    running: bool
    paused: bool
    complete: bool
    error: str | None
```

### 2. Multi-Codec Video Clip Fallback
v1.0 hardcoded the XVID codec, which failed on many systems. v2.0 tries 4 codecs in order:
```python
codecs_to_try = [
    ('avc1', '.mp4'),   # H.264 — best for web browsers
    ('mp4v', '.mp4'),   # MPEG-4 — broad compatibility
    ('XVID', '.avi'),   # Reliable on Windows
    ('MJPG', '.avi')    # Motion JPEG — last resort
]
```

### 3. Completion Ratio Monitoring
After processing, the engine checks if < 95% of frames were processed without a user stop — and logs a clear warning. This helps debug silent failures without crashing the UI.

### 4. Safe Video Naming
Uploaded videos are renamed to `footage_{timestamp}.ext` before being copied to the task folder, preventing filename character issues that caused crashes in v1.0.

---

## ⚙️ Configuration

```yaml
# config.yaml (optional override)
frame_skip: 5              # Process every 5th frame
detection_threshold: 0.5   # Max face distance for a valid match
mask_std_threshold: 20     # Below this grayscale std-dev = mask detected
clip_duration_seconds: 5   # Duration of auto-recorded clips on detection
max_reference_images: 4    # Max reference photos per task
```

---

## 🔧 Tech Stack

| Layer | Technology |
|---|---|
| **Computer Vision** | OpenCV 4.12, face_recognition 1.3.0 |
| **Deep Learning** | dlib (ResNet face encoder), face_recognition_models |
| **Web Framework** | Streamlit 1.51.0 |
| **Video Processing** | FFmpeg via `ffmpeg-python` |
| **Data & Reporting** | pandas 2.3.3, numpy |
| **Image Handling** | Pillow 12.0.0 |
| **Configuration** | PyYAML |
| **Concurrency** | Python `threading.Thread` + `threading.Event` |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- Windows 10/11
- For dlib on Windows: **Visual Studio Build Tools** with C++ Desktop Development workload

### Installation

```sh
# Clone the repository
git clone https://github.com/yourusername/Foresight-AI-v2.git
cd Foresight-AI-v2

# Install dependencies
pip install -r requirements.txt

# Run the web app
streamlit run main.py
```

The app opens automatically at **http://localhost:8501**

---

## 📈 Usage

1. **Create a Task** — Enter a name → Click _Create New Task_ (creates the folder structure)
2. **Upload Video** — Drag & drop a `.mp4`, `.avi`, or `.mov` file
3. **Add Reference Images** — Upload 1–4 photos of the person
4. **Start Detection** — Click ▶️ _Start Detection_, watch live preview + progress bar
5. **Control** — Pause ⏸️ / Resume ▶️ / Stop ⏹️ at any time
6. **Results** — After completion, browse detected faces, reports, clips in the browser

---

## 📊 Project Evolution

```
v1.0 — Desktop application (CustomTkinter)
  ↓  Problem: Not portable, codec failures, no web access
v2.0 — Web application (Streamlit)
  ✅ Browser-accessible UI
  ✅ Multi-codec fallback
  ✅ Inline video/report viewer
  ✅ Thread-safe shared state
  ✅ Upgraded all core dependencies
```
> This project follows a **continuous development** model — each version addresses real-world issues discovered during use and systematically upgrades the system while preserving the core AI pipeline.

---

## 🗺️ Roadmap

- [ ] Real-time RTSP/webcam stream support
- [ ] GPU acceleration (CUDA dlib build)
- [ ] Trained CNN for robust mask classification
- [ ] Multi-person simultaneous tracking
- [ ] Interactive HTML/dashboard reports
- [ ] Docker containerization for cross-platform deployment
- [ ] REST API wrapper for headless use

---

## 📄 License

[MIT License](LICENSE)

---

## 🙏 Acknowledgements

- [ageitgey/face_recognition](https://github.com/ageitgey/face_recognition)
- [davisking/dlib](https://github.com/davisking/dlib)
- [streamlit/streamlit](https://github.com/streamlit/streamlit)

---

> *Foresight AI v2.0 — Continuously developed using Prompt Engineering as an end-to-end Computer Vision solution for public safety applications.*