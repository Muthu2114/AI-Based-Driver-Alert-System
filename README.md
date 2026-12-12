# AI and IoT Based Driver Drowsiness Detection and Accident Prevention System

**Academic Project - Final Year**

## ⚠️ IMPORTANT DISCLAIMER

This is an **experimental prototype for academic demonstration purposes only**.

- **NO real vehicle control** is implemented
- **NO steering control** is implemented
- Input is from a **laptop webcam** or **recorded video**
- This system is **NOT intended for real-world driving applications**

---

## Project Overview

This project implements a multi-module driver monitoring system that detects:

1. **Module 1**: Driver Drowsiness Detection (Eyes, Yawning, Head Position)
2. **Module 2**: Driver Distraction Detection (Mobile Phone Detection)
3. **Module 3**: Physiological Monitoring (Heart Rate via ESP32)
4. **Fusion Module**: Combined risk assessment

## Technology Stack

- **Python 3.12**
- **OpenCV** - Video processing and face landmark visualization
- **MediaPipe** - Face mesh detection and facial landmark extraction
- **TensorFlow/Keras** - Neural network framework (CNN-LSTM ready)
- **Ultralytics YOLOv8** - Object detection for phone detection
- **PySerial** - ESP32 heart rate sensor communication
- **NumPy** - Numerical computations

## Project Structure

```
Driver_Drowsiness_AI/
│
├── src/
│   ├── video/              # Video input handling
│   ├── face_detection/     # Face landmark detection
│   ├── drowsiness/         # Drowsiness detection logic
│   ├── distraction/        # Distraction detection (Module 2)
│   ├── physiological/      # Heart rate monitoring (Module 3)
│   ├── fusion/            # Multi-module fusion
│   └── alerts/            # Visual and audio alerts
│
├── models/                 # Pre-trained models and weights
├── data/
│   ├── test_videos/       # Test video samples
│   └── outputs/           # Generated outputs
│
├── config/                # Configuration files
├── run_module1.py        # Module 1: Drowsiness Detection
├── run_module2.py        # Module 2: Distraction Detection
├── run_module3.py        # Module 3: Physiological Monitoring
├── run_system.py         # Fusion system
├── requirements.txt      # Python dependencies
├── README.md            # This file
└── .gitignore
```

---

## Installation

### Prerequisites

- Python 3.12
- Windows/Linux/macOS with webcam or video file
- ~2GB disk space for models

### Setup Steps

1. **Clone or download the project**
   ```bash
   cd Driver_Drowsiness_AI
   ```

2. **Create virtual environment** (recommended)
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### Module 1: Drowsiness Detection

**Using webcam:**
```bash
python run_module1.py --video 0
```

**Using video file:**
```bash
python run_module1.py --video data/test_videos/test.mp4
```

**Controls:**
- Press `Q` to quit
- Live display shows:
  - Face detection status
  - Eyes open/closed
  - Yawning detection
  - Drowsiness alert status
  - FPS counter

**Output:**
- Real-time visual display with status overlay
- Audio alert when drowsiness detected
- Console messages for debugging

---

### Module 2: Distraction Detection

**Using webcam:**
```bash
python run_module2.py --video 0
```

**Using video file:**
```bash
python run_module2.py --video data/test_videos/test.mp4
```

**Detects:**
- Mobile phone presence
- Other distraction-related objects

---

### Module 3: Physiological Monitoring

**ESP32 Hardware Setup:**
- Connect MAX30102 heart rate sensor to ESP32
- Upload ESP32 firmware (provides serial data)
- Connect ESP32 via USB

**Run:**
```bash
python run_module3.py
```

**Demo Mode:**
If hardware not available, demo mode generates test values (clearly labeled as DEMO).

---

### Complete System (Fusion Module)

**Run all modules together:**
```bash
python run_system.py
```

**Integrated decision logic:**
- Drowsy + Phone Detected → **HIGH RISK ALERT**
- Drowsy only → **DROWSINESS ALERT**
- Phone detected → **DISTRACTION ALERT**
- Normal → **DRIVER ALERT**

---

## Module 1: Drowsiness Detection Details

### Features Extracted

1. **Eye Aspect Ratio (EAR)**
   - Calculated from eye landmarks
   - Low EAR (<0.25) indicates eye closure
   - Based on: "Real-Time Eye Blink Detection using Facial Landmarks" (Tereza Soukupová)

2. **Mouth Aspect Ratio (MAR)**
   - Calculated from mouth landmarks
   - High MAR indicates yawning
   - Used to detect fatigue signs

3. **Head Position and Movement**
   - Detected from face outline
   - Tracks head tilt and nodding

### Detection Algorithm

**Rule-Based Approach (Current - Review II Prototype)**
- Analyzes temporal sequences of facial features
- Combines multiple drowsiness indicators
- Uses consecutive frame analysis for robustness

**CNN-LSTM Architecture (Ready for Training)**
- Framework prepared for future training
- Requires labeled training dataset
- Will replace rule-based detector after training

### Temporal Analysis

- Maintains history of last 10 frames
- Checks for prolonged patterns
- Generates alert only after consistent detection

### Alert System

**Visual Alerts:**
- Status overlay on video display
- Color-coded indicators (Red=Drowsy, Orange=Warning, Green=Normal)

**Audio Alerts:**
- Beep sound when drowsiness detected
- Disables when alert acknowledged

---

## Implementation Notes

### Important Points

1. **No Accuracy Claims**
   - Rule-based detector uses empirically-chosen thresholds
   - Not validated against large dataset
   - For demo/prototype purposes only

2. **Resource Handling**
   - Graceful webcam failure handling
   - Handles missing video files
   - Proper resource cleanup on exit

3. **Modular Design**
   - Each module is independent
   - Can be developed by different team members
   - Easy to extend and integrate

4. **GPU Support**
   - OpenCV uses CPU by default
   - TensorFlow can use GPU if available
   - Set environment: `CUDA_VISIBLE_DEVICES=0`

---

## Development Roadmap

### ✅ Completed (Module 1)
- Face detection with MediaPipe
- Eye closure detection
- Yawning detection
- Rule-based drowsiness detector
- Alert system

### 🔄 In Progress
- Module 2: Phone detection with YOLOv8
- Module 3: ESP32 heart rate integration

### 📋 Future Enhancements
- Train CNN-LSTM with labeled data
- Add facial recognition for driver profiling
- Implement vehicle interface (CAN bus)
- Add driver profile adaptation
- Mobile app integration

---

## Troubleshooting

### Webcam Not Opening
```
ERROR: Could not open webcam (camera index 0)
```
**Solution:**
- Check if camera is connected and not used by other applications
- Try different camera index: `--video 1` or `--video 2`
- Restart the program

### Face Not Detected
- Ensure adequate lighting
- Face should be clearly visible
- Try adjusting camera angle and distance
- MediaPipe works best with full frontal faces

### Low FPS
- Reduce frame resolution in `config.py`
- Close other CPU-intensive applications
- Disable landmark drawing if not needed

### Import Errors
```
ModuleNotFoundError: No module named 'cv2'
```
**Solution:**
```bash
pip install -r requirements.txt
```

---

## Project Team

**Academic Institution:** [Your University]  
**Project Title:** AI and IoT Based Driver Drowsiness Detection and Accident Prevention System  
**Academic Year:** [2024-2025]

---

## References

1. Tereza Soukupová, Jan Tereza. "Real-Time Eye Blink Detection using Facial Landmarks." 21st computer vision winter workshop. 2016.
2. MediaPipe Face Mesh Documentation. https://mediapipe.dev/
3. Ultralytics YOLOv8 Documentation. https://docs.ultralytics.com/
4. TensorFlow/Keras Documentation. https://www.tensorflow.org/

---

## License

This project is provided for academic purposes only.

---

## Last Updated
August 30, 2026
