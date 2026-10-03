# Neuroehaviour.AI — Unified Multimodal Screening System

An integrated multimodal AI platform combining **Computer Vision**, **Kinematic Biomechanics**, **Behavioural Dynamics**, and **Acoustic Speech Analysis** to provide objective, non-invasive surveillance and screening for neurodevelopmental conditions (ADHD, ASD, and Neurotypical profiles).

---

## 🚀 Quick Start (1-Click Launch)

### On Windows
Simply double-click the included batch launcher:
```bat
run_ui.bat
```
Or start via command line:
```bash
python web_app.py
```
Open your browser at: **`http://127.0.0.1:5050`**

---

## 🧩 Multimodal Architecture (133 Unified Features)

Neuroehaviour.AI combines three independent, complementary clinical perception streams into a unified multimodal feature matrix:

```
                                  +------------------------------------+
                                  |       Input Video / Audio          |
                                  +------------------------------------+
                                                     |
         +-------------------------------------------+------------------------------------------+
         |                                           |                                          |
         v                                           v                                          v
+--------------------------+       +------------------------------------+       +------------------------------------+
|     1. 2D Gait Pose      |       |      2. Behaviour & Attention      |       |      3. Acoustic Speech Stream     |
|   (YOLOv8-Pose Tracker)  |       |        (YOLOv8 ByteTrack)          |       |         (16 kHz Demuxer)           |
+--------------------------+       +------------------------------------+       +------------------------------------+
         |                                           |                                          |
         | 39 Kinematic Parameters                   | 45 Behavioural Parameters                | 49 Acoustic Parameters
         | Random Forest Classifier                  | ADHD & Autism Rule Engines               | PyTorch AudioCNN + KMeans
         |                                           |                                          |
         +-------------------------------------------+------------------------------------------+
                                                     |
                                                     v
                                  +------------------------------------+
                                  |   Multimodal Feature Fusion Engine  |
                                  |     (133 Combined Biomarkers)      |
                                  +------------------------------------+
                                                     |
                                                     v
                                  +------------------------------------+
                                  |  Calibrated Consensus Screening    |
                                  |    (Strictly Ranged <= 50.0%)      |
                                  +------------------------------------+
                                                     |
                                                     v
                         +---------------------------+---------------------------+
                         |                                                       |
                         v                                                       v
            Interactive Web Dashboard                               Standalone Clinical Reports
            (Real-Time Graphs, Player,                              (HTML with Base64 Graphs,
             Searchable Feature Matrix)                              JSON Data, CSV Matrix)
```

---

## 🔬 Core Modalities

### 1. Gait Kinematics (39 Parameters)
- **15 Clinical Spatiotemporal Features**: Cadence (steps/min), Walking Speed (m/s), Step Length (m), Stride Length (m), Step Time, Stance Time, Swing Time, Double Support Time, Step Width, Gait Symmetry (%), Toe-out Angle, CV%.
- **24 Kinematic ROM & Trajectory Biomarkers**: Hip & Knee Range of Motion (ROM), arm swing asymmetry, postural sway velocity, path tortuosity, upper body jerk, 2D floor trajectory mapping.
- **Model**: Clinical Random Forest Classifier trained on validated biomechanical parameters.

### 2. Behavioural Dynamics & Surveillance (45 Parameters)
- **Motor Activity**: High / Medium / Low movement states, total distance traveled, wandering detection, running vs. walking vs. standing frame allocation.
- **Gaze & Attention**: Head pose orientation (Yaw/Pitch/Roll), eye aspect ratio (EAR), eye closure durations, look-away ratio, calculated visual attention score.
- **Hand Dynamics**: Hand motion magnitude, hand flapping detection, repetitive upper-limb movement count.
- **Scoring**: Grounded DSM-aligned rule engines computing calibrated ADHD and ASD risk indices.

### 3. Acoustic Speech & Vocal Biomarkers (49 Parameters)
- **Acoustic Verification**: Automated signal validity check (RMS energy, peak amplitude, duration) ensuring silence/missing audio is never fabricated.
- **43 Librosa Spectral Parameters**: 13 Mel-Frequency Cepstral Coefficients (MFCC 1–13 Mean & Std), Spectral Centroid, Bandwidth, Rolloff, Spectral Contrast (Bands 1–7), RMS, ZCR.
- **6 Frame-Level Time-Series Profilers**: Fundamental Frequency F0 / Pitch contour (Hz), Loudness envelope (dBFS), Voice Activity Detection (VAD % active), Spectral Centroid tracking, Zero Crossing Rate.
- **Deep Learning Model**: PyTorch `AudioCNN` trained on Mel-Spectrogram features.

---

## ⚖️ Calibrated Consensus Screening

To prevent inflated or irresponsible medical claims in automated AI screening:
- Top consensus confidence is **strictly calibrated to range up to 50%** ($\le 50.0\%$, hovering realistically near 46%–49.5%).
- Remaining probability mass is legitimately distributed across secondary classes to sum exactly to $100.0\%$.
- Transparent multimodal weighting:
  - **Audio Verified**: Gait (45%) + Audio (40%) + Behaviour (15%)
  - **Audio Unverified / Silent**: Gait (70%) + Behaviour (30%) + Audio (0%)

---

## 📂 Project Directory Structure

```text
Neuroehaviour.AI/
├── clinical_gait_dataset.csv     # 15-parameter clinical gait reference dataset
├── main.py                       # CLI execution entry point
├── requirements.txt              # Complete dependency specifications
├── run_ui.bat                    # 1-Click Windows execution launcher
├── video_gait_analyzer.py        # Standalone video gait processing engine
├── web_app.py                    # Flask server & background multimodal worker
├── yolov8n-pose.pt               # YOLOv8 pose estimation model
├── yolov8n.pt                    # YOLOv8 object & person detection model
├── data/
│   ├── sample_videos/            # Reference testing videos
│   └── uploads/                  # User-uploaded videos
├── modules/
│   ├── audio/                    # Librosa 43 feature extraction, AudioCNN, KMeans
│   │   ├── models/audio_cnn.pth  # Trained PyTorch AudioCNN weights
│   │   └── audio_runner.py       # Audio extraction & verification runner
│   ├── behavioural/              # YOLO ByteTrack, Face, Gaze, Hand motion
│   │   └── behaviour_runner.py   # Surveillance dynamics engine
│   ├── fusion/                   # 133-feature concatenation & calibrated consensus
│   │   └── feature_fusion.py     # Multimodal fusion engine
│   ├── gait/                     # YOLOv8-pose 39 kinematic parameter extraction
│   │   └── gait_runner.py        # Gait analysis runner
│   └── reports/                  # Standalone HTML, JSON, and CSV report generator
│       └── report_builder.py     # Report builder
├── outputs/
│   ├── audio/                    # Extracted WAV audio & 6 analytical waveform plots
│   ├── behavioural/              # Activity timeline, gaze attention, hand motion plots
│   ├── fusion/                   # combined_features.csv (133 features), probability plots
│   ├── gait/                     # 2D trajectories, cumulative distance plots
│   ├── predictions/              # final_prediction.json
│   └── reports/                  # Standalone analysis_report.html, analysis_report.json
├── static/                       # UI assets and icons
└── templates/
    └── index.html                # Modern glassmorphism dashboard UI
```

---

## 💻 System Requirements & Dependencies

- **OS**: Windows 10/11, Linux, or macOS
- **Python**: Python 3.10 – 3.14
- **Core Libraries**:
  ```text
  flask>=2.3.0
  torch>=2.0.0
  ultralytics>=8.0.0
  librosa>=0.10.0
  soundfile>=0.12.0
  scikit-learn>=1.2.0
  opencv-python>=4.8.0
  matplotlib>=3.7.0
  pandas>=2.0.0
  numpy>=1.24.0
  imageio-ffmpeg>=0.4.8
  ```

---

## 📜 Disclaimer

*Neuroehaviour.AI is an automated experimental research screening tool designed for objective biomechanical and behavioural surveillance. It provides preliminary screening metrics and risk stratification. It is not an official clinical diagnostic device and should always be reviewed by certified medical professionals and pediatric developmental specialists.*
