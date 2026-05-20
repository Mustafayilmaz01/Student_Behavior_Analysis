# 🎓 ClassroomAI

> **Real-time classroom behaviour analysis powered by YOLOv8, RT-DETR, and MediaPipe.**

ClassroomAI is a Streamlit application that uses computer-vision models to monitor student engagement in a classroom setting. It detects eight distinct behaviours, raises live alerts, tracks per-student timelines, and lets you benchmark two object-detection architectures side-by-side.

---

## 📸 Screenshots

### Streamlit Dashboard
![Streamlit Dashboard](streamlit.png)

### Annotated Detection Output
![Annotated Frame](etiketlenmis.png)

---

## ✨ Features

| Feature | Details |
|---|---|
| **8-class behaviour detection** | `sleeping` · `lookingtelephone` · `lookingaround` · `lookingboard` · `lookingcomputer` · `reading` · `raising_hand` · `stand` |
| **Live webcam stream** | Frame-by-frame inference with per-student bounding boxes and a real-time HUD |
| **Video file analysis** | Upload any video; annotated output is exported as a browser-compatible H.264 MP4 |
| **Image batch analysis** | Upload one or more images; side-by-side original vs. annotated view |
| **Per-student report** | Timeline charts, alert snapshots, engagement scores for each tracked student |
| **Model comparison** | YOLOv8 ↔ RT-DETR head-to-head on the same video with accuracy/speed charts |
| **Custom model upload** | Drop in your own `best.pt` and ClassroomAI auto-detects class names and colours |
| **MediaPipe fallback** | If no custom model is loaded, YOLO11n (COCO) + MediaPipe EAR / head-pose activates |
| **Archive tab** | Browse, preview, and download all saved videos, images, and JSON reports |

---

## 🗂 Project Structure

```
ClassroomAI/
├── app.py                   # Streamlit entry point (7 tabs)
├── utils/
│   ├── __init__.py
│   ├── detector.py          # Core MediaPipe detection engine
│   ├── yolo_detector.py     # HybridDetector (YOLOv8 + MediaPipe)
│   ├── rtdetr_detector.py   # RT-DETR wrapper
│   ├── comparison_tab.py    # Side-by-side model benchmark UI
│   └── video_utils.py       # H.264 re-encode helpers (PyAV / ffmpeg)
└── outputs/
    └── demo_results/        # Auto-saved videos, images, JSON reports
```

---

## 🚀 Getting Started

### 1. Install dependencies

```bash
pip install streamlit ultralytics mediapipe opencv-python av numpy pandas matplotlib
```

> **Windows note:** Some MediaPipe builds expose `mediapipe.python.solutions` instead of `mp.solutions`. ClassroomAI handles this automatically with a three-path compatibility bridge.

### 2. Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

### 3. (Optional) Load your custom model

In the left sidebar, upload your `best.pt` file trained on the eight classroom behaviour classes. Without it the app falls back to COCO YOLO11n + MediaPipe.

---

## 🧠 Detection Logic

### Custom model mode (recommended)
`HybridDetector` runs your YOLOv8 model with ByteTrack tracking (`use_tracking=True`). Classes in the **alert** group (`sleeping`, `lookingtelephone`) and **warn** group (`lookingaround`) trigger sidebar alerts. Classes in the **positive** group (`lookingboard`, `lookingcomputer`, `reading`, `stand`, `raising_hand`) contribute to the focus score.

### COCO fallback mode
When no custom model is available:
- **EAR (Eye Aspect Ratio)** via MediaPipe FaceMesh detects drowsiness.
- **Head-pose (PnP + RQDecomp)** detects pitch (sleep) and yaw (looking away).
- **Wrist/shoulder geometry** via MediaPipe Pose detects raised hands.

### Lite fallback mode
If MediaPipe cannot be loaded at all, an OpenCV Haar Cascade detector activates for basic face detection and eye-open/closed classification.

---

## 📊 Behaviour Classes

| Class | Emoji | Group | Alert? |
|---|---|---|---|
| `sleeping` | 😴 | alert | ⚠️ Yes |
| `lookingtelephone` | 📱 | alert | ⚠️ Yes |
| `lookingaround` | 👀 | warn | ⚠️ Yes |
| `lookingboard` | 📋 | positive | ✓ No |
| `lookingcomputer` | 💻 | positive | ✓ No |
| `reading` | 📖 | positive | ✓ No |
| `raising_hand` | ✋ | positive | ✓ No |
| `stand` | 🧍 | positive | ✓ No |

---

## 🎬 Video Pipeline

ClassroomAI writes frames with `mp4v` (widely supported for encoding) and then re-encodes to H.264 for browser playback using **PyAV** (no system ffmpeg required). If PyAV fails, it falls back to a system `ffmpeg` call. The helper lives in `utils/video_utils.py`.

```python
from utils.video_utils import video_bytes_for_streamlit

video_bytes = video_bytes_for_streamlit("outputs/demo_results/my_video.mp4")
st.video(video_bytes)
```

---

## ⚖️ Model Comparison Tab

Upload a video and the **Comparison** tab runs it through both **YOLOv8** and **RT-DETR** in parallel, then shows:
- Side-by-side annotated video players
- Per-class detection count bar charts
- Processing speed (FPS) comparison
- Exportable JSON report for both runs

---

## 📈 Training Results & Model Evaluation

Both models were trained on the same 8-class student behaviour dataset (2,547 labelled images, 70/20/10 train/val/test split) with identical augmentation pipelines (mosaic, random flip, HSV jitter) and batch size 16 at 640×640 resolution.

### Training Configuration

| Parameter | YOLOv8n | RT-DETR |
|---|---|---|
| Base model | `yolov8n.pt` | `rtdetr-resnet50` |
| Epochs trained | 100 | 29 (early stop, patience=10) |
| Best epoch | 100 | 25 |
| Batch size | 16 | 16 |
| Image size | 640×640 | 640×640 |
| Loss functions | Box + Cls + DFL | GIoU + L1 + Cls |
| Post-processing | NMS | None (end-to-end) |
| Training device | CPU | GPU (CUDA) |

---

### YOLOv8n — Epoch-by-Epoch Metrics

| Metric | Epoch 1 | Epoch 25 | Epoch 50 | Epoch 75 | Epoch 100 (Final) |
|---|---|---|---|---|---|
| mAP@50 | 0.370 | 0.704 | 0.780 | 0.804 | **0.819** |
| mAP@50-95 | 0.199 | 0.395 | 0.471 | 0.489 | **0.500** |
| Precision | 0.648 | 0.774 | 0.772 | 0.797 | **0.807** |
| Recall | 0.303 | 0.681 | 0.749 | 0.764 | **0.794** |
| Train Box Loss | 1.535 | 1.117 | 1.067 | 0.982 | 0.915 |
| Train Cls Loss | 2.673 | 1.012 | 0.783 | 0.589 | 0.487 |
| Val Box Loss | 1.412 | 1.212 | 1.158 | 1.124 | 1.112 |

All three loss functions declined consistently and monotonically over 100 epochs. The mAP@50 curve continued rising through the final epoch, suggesting further gains are possible with additional training. The `sleeping` class achieved the highest individual F1 (≈ 0.89), while `stand` showed the lowest (F1 ≈ 0.50) due to limited training samples and visual overlap with upright postures.

**Best F1:** 0.78 at confidence threshold 0.373

---

### RT-DETR — Epoch-by-Epoch Metrics

| Metric | Epoch 1 | Epoch 5 | Epoch 10 | Epoch 15 | Epoch 20 | Epoch 25 (Best) | Epoch 29 (Final) |
|---|---|---|---|---|---|---|---|
| mAP@50 | 0.428 | 0.677 | 0.743 | 0.774 | 0.829 | **0.836** | 0.807 |
| mAP@50-95 | 0.231 | 0.389 | 0.451 | 0.464 | 0.487 | **0.484** | 0.492 |
| Precision | 0.617 | 0.583 | 0.734 | 0.733 | 0.800 | **0.833** | 0.791 |
| Recall | 0.524 | 0.722 | 0.735 | 0.787 | 0.783 | **0.795** | 0.785 |
| Train GIoU Loss | 0.902 | 0.441 | 0.395 | 0.372 | 0.364 | 0.361 | 0.370 |
| Train Cls Loss | 2.912 | 0.538 | 0.495 | 0.481 | 0.480 | 0.476 | 0.479 |
| Val GIoU Loss | 0.432 | 0.375 | 0.362 | 0.358 | 0.357 | 0.358 | 0.355 |

RT-DETR converged considerably faster than YOLOv8n — GIoU and L1 losses reached near-plateau by epoch 10. Training stopped at epoch 29 when validation mAP@50 failed to improve for 10 consecutive epochs. The `sleeping` class again achieved the highest individual F1 (≈ 0.88).

**Best F1:** 0.77 at confidence threshold 0.581

---

### Head-to-Head Comparison

| Metric | YOLOv8n (Epoch 100) | RT-DETR (Epoch 25, Best) |
|---|---|---|
| mAP@50 | 0.819 | **0.836** (+0.017) |
| mAP@50-95 | **0.500** | 0.484 (−0.016) |
| Precision | 0.807 | **0.833** (+0.026) |
| Recall | **0.794** | 0.795 (+0.001) |
| F1 (all classes) | 0.78 @ conf 0.373 | 0.77 @ conf 0.581 |
| Epochs to best | 100 | **25** |
| Training device | CPU | GPU |
| CPU inference FPS | **13–15 FPS** | 3–5 FPS |
| Early stop trigger | None | Patience=10, stopped ep. 29 |

**Key takeaways:**

RT-DETR achieves a higher peak mAP@50 (+0.017) and converges significantly faster (25 vs. 100 epochs), demonstrating the stronger representational capacity of the transformer architecture. However, it requires GPU training and is ~3–5× slower on CPU inference.

YOLOv8n is the recommended deployment model for CPU-only environments: it delivers higher recall, more balanced per-class performance, and runs at 13–15 FPS on a standard laptop without a GPU.

The `lookingtelephone` class showed notably higher false negatives in RT-DETR (267 missed vs. 50 for YOLOv8n), while both models struggled most with `stand` and `lookingcomputer` due to visual ambiguity with adjacent classes.

---

## 🛠 Technology Stack

`Python 3.10+` · `Streamlit` · `Ultralytics YOLOv8` · `MediaPipe` · `OpenCV` · `PyAV` · `NumPy` · `Pandas` · `Matplotlib`

---

## 📄 Output Files

All results are saved to `outputs/demo_results/`:

| Type | Naming convention | Description |
|---|---|---|
| Annotated video | `vid_YYYYMMDD_HHMMSS_h264.mp4` | H.264 re-encoded, browser-ready |
| Alert snapshot | `snap_YYYYMMDD_HHMMSS.jpg` | Frame captured at alert moment |
| JSON report | `report_YYYYMMDD_HHMMSS.json` | Per-frame class counts & metadata |

---

## 📝 License

This project is for academic and research use. See `LICENSE` for details.
