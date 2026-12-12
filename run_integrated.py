"""
Integrated Driver Safety Monitoring System

Modules:
    Module 1 - Drowsiness Detection
    Module 2 - Driver Distraction Detection
    Module 3 - Intelligent Risk Assessment
    Module 4 - Intelligent Alert System

Usage:
    python run_integrated.py

Press Q to quit.
"""

import cv2
import time
import sys
from pathlib import Path

# ---------------------------------------------------------
# Project root
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------
# Import project modules
# ---------------------------------------------------------

from config import config

from src.video.video_handler import VideoHandler
from src.face_detection.face_detector import FaceDetector
from src.drowsiness.feature_extractor import FeatureExtractor
from src.drowsiness.drowsiness_detector import DrowsinessDetector
from src.distraction.distraction_detector import DistractionDetector
from src.risk_assessment.risk_assessor import RiskAssessor
from src.alerts.alert_system import AlertSystem


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

CAMERA_INDEX = 0

YOLO_MODEL = "yolov8n.pt"

YOLO_CONFIDENCE = 0.30


# ---------------------------------------------------------
# Helper: calculate drowsiness score
# ---------------------------------------------------------

def calculate_drowsiness_score(detection_result):
    """
    Convert Module 1 drowsiness confidence
    into a 0-100 score.
    """

    if detection_result is None:
        return 0.0

    confidence = detection_result.get(
        "drowsiness_confidence",
        0.0
    )

    # Convert 0-1 confidence to percentage
    score = float(confidence) * 100.0

    # If prolonged eye closure is detected,
    # maintain a minimum meaningful score.
    if detection_result.get("prolonged_closure", False):
        score = max(score, 70.0)

    elif detection_result.get("prolonged_yawning", False):
        score = max(score, 50.0)

    return max(0.0, min(100.0, score))


# ---------------------------------------------------------
# Draw Module 3 panel
# ---------------------------------------------------------

def draw_risk_panel(
    frame,
    drowsiness_score,
    distraction_score,
    risk_result
):
    """
    Draw Module 3 intelligent risk assessment
    in the bottom-right corner.
    """

    h, w = frame.shape[:2]

    # -----------------------------------------------------
    # Panel dimensions
    # -----------------------------------------------------

    panel_width = 470
    panel_height = 205

    x1 = max(10, w - panel_width - 15)
    y1 = max(10, h - panel_height - 15)

    x2 = w - 15
    y2 = h - 15

    # -----------------------------------------------------
    # Semi-transparent background
    # -----------------------------------------------------

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (x1, y1),
        (x2, y2),
        (0, 0, 0),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.75,
        frame,
        0.25,
        0,
        frame
    )

    # -----------------------------------------------------
    # Border
    # -----------------------------------------------------

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (255, 255, 255),
        2
    )

    # -----------------------------------------------------
    # Risk information
    # -----------------------------------------------------

    overall_score = risk_result["overall_risk_score"]
    risk_level = risk_result["risk_level"]

    # -----------------------------------------------------
    # Risk colour
    # -----------------------------------------------------

    if risk_level == "LOW":

        risk_color = (0, 255, 0)

    elif risk_level == "MEDIUM":

        risk_color = (0, 165, 255)

    else:

        risk_color = (0, 0, 255)

    # -----------------------------------------------------
    # Title
    # -----------------------------------------------------

    cv2.putText(
        frame,
        "MODULE 3: INTELLIGENT RISK ASSESSMENT",
        (x1 + 15, y1 + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    # -----------------------------------------------------
    # Module 1 score
    # -----------------------------------------------------

    cv2.putText(
        frame,
        f"Drowsiness Score : {drowsiness_score:.0f}%",
        (x1 + 15, y1 + 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2
    )

    # -----------------------------------------------------
    # Module 2 score
    # -----------------------------------------------------

    cv2.putText(
        frame,
        f"Distraction Score: {distraction_score:.0f}%",
        (x1 + 15, y1 + 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2
    )

    # -----------------------------------------------------
    # Overall risk
    # -----------------------------------------------------

    cv2.putText(
        frame,
        f"Overall Risk     : {overall_score:.0f}%",
        (x1 + 15, y1 + 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        risk_color,
        2
    )

    # -----------------------------------------------------
    # Risk level
    # -----------------------------------------------------

    cv2.putText(
        frame,
        f"Risk Level       : {risk_level}",
        (x1 + 15, y1 + 157),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        risk_color,
        2
    )

    # -----------------------------------------------------
    # Recommendation
    # -----------------------------------------------------

    recommendation = risk_result.get(
        "recommendation",
        ""
    )

    # Keep recommendation short for display
    if len(recommendation) > 48:
        recommendation = recommendation[:45] + "..."

    cv2.putText(
        frame,
        recommendation,
        (x1 + 15, y1 + 188),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (220, 220, 220),
        1
    )

    return frame


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    print("\n" + "=" * 70)
    print("      INTEGRATED DRIVER SAFETY MONITORING SYSTEM")
    print("=" * 70)

    print("\nInitializing modules...")

    # -----------------------------------------------------
    # Module 1
    # -----------------------------------------------------

    print("\n[MODULE 1]")
    print("Loading MediaPipe Face Detector...")

    face_detector = FaceDetector()

    print("✓ Face detector ready")

    print("Loading Drowsiness Detector...")

    drowsiness_detector = DrowsinessDetector(
        config=config
    )

    print("✓ Drowsiness detector ready")

    # -----------------------------------------------------
    # Module 2
    # -----------------------------------------------------

    print("\n[MODULE 2]")
    print("Loading YOLOv8...")

    distraction_detector = DistractionDetector(
        model_path=YOLO_MODEL,
        confidence=YOLO_CONFIDENCE,
        persistence_frames=12,
        decay_frames=20
    )

    print("✓ YOLOv8 distraction detector ready")

    # -----------------------------------------------------
    # Module 3
    # -----------------------------------------------------

    print("\n[MODULE 3]")
    print("Loading Risk Assessment Engine...")

    risk_assessor = RiskAssessor(
        drowsiness_weight=0.55,
        distraction_weight=0.45
    )

    print("✓ Risk Assessment Engine ready")

    # -----------------------------------------------------
    # Module 4
    # -----------------------------------------------------

    print("\n[MODULE 4]")
    print("Loading Intelligent Alert System...")

    alert_system = AlertSystem(
        config=config
    )

    print("✓ Intelligent Alert System ready")

    # -----------------------------------------------------
    # Webcam
    # -----------------------------------------------------

    print("\n[CAMERA]")
    print("Opening webcam...")

    video_handler = VideoHandler(CAMERA_INDEX)

    if not video_handler.open():

        print("\nERROR: Could not open webcam.")

        face_detector.release()
        alert_system.release()

        return

    properties = video_handler.get_properties()

    print("✓ Webcam opened successfully")

    print(
        f"Resolution: "
        f"{properties['width']}x{properties['height']}"
    )

    print(
        f"FPS: "
        f"{properties['fps']}"
    )

    print("\n" + "=" * 70)
    print("INTEGRATED SYSTEM READY")
    print("=" * 70)

    print("\nModule 1 → Drowsiness")
    print("Module 2 → Distraction")
    print("Module 3 → Risk Assessment")
    print("Module 4 → Intelligent Alert System")

    print("\nPress Q to quit.\n")

    # -----------------------------------------------------
    # Runtime variables
    # -----------------------------------------------------

    previous_landmarks = None

    frame_count = 0

    fps_start = time.time()

    fps_counter = 0

    current_fps = 0.0

    # -----------------------------------------------------
    # Main processing loop
    # -----------------------------------------------------

    try:

        while True:

            # -------------------------------------------------
            # Read webcam frame
            # -------------------------------------------------

            success, frame = video_handler.read()

            if not success or frame is None:

                print(
                    "\nERROR: Could not read webcam frame."
                )

                break

            frame_count += 1

            # -------------------------------------------------
            # Resize
            # -------------------------------------------------

            frame = cv2.resize(
                frame,
                (
                    config.FRAME_WIDTH,
                    config.FRAME_HEIGHT
                )
            )

            # =================================================
            # MODULE 1
            # DROWSINESS DETECTION
            # =================================================

            face_result = face_detector.detect(frame)

            face_detected = face_result.get(
                "face_detected",
                False
            )

            landmarks = face_result.get(
                "landmarks",
                None
            )

            detection_result = None

            if face_detected and landmarks is not None:

                # ---------------------------------------------
                # Extract EAR / MAR / head movement
                # ---------------------------------------------

                features = FeatureExtractor.extract_features(
                    landmarks,
                    previous_landmarks
                )

                if features is not None:

                    detection_result = (
                        drowsiness_detector.detect(
                            features
                        )
                    )

                else:

                    detection_result = (
                        drowsiness_detector._default_result()
                    )

                previous_landmarks = landmarks.copy()

            else:

                detection_result = (
                    drowsiness_detector._default_result()
                )

                previous_landmarks = None

            # -------------------------------------------------
            # Calculate Module 1 score
            # -------------------------------------------------

            drowsiness_score = calculate_drowsiness_score(
                detection_result
            )

            # =================================================
            # MODULE 2
            # DISTRACTION DETECTION
            # =================================================

            distraction_result = (
                distraction_detector.detect(frame)
            )

            distraction_score = float(
                distraction_result.get(
                    "score",
                    0.0
                )
            )

            # =================================================
            # MODULE 3
            # RISK ASSESSMENT
            # =================================================

            risk_result = risk_assessor.calculate_risk(
                drowsiness_score=drowsiness_score,
                distraction_score=distraction_score
            )

            risk_result["recommendation"] = (
                risk_assessor.get_recommendation(
                    risk_result["risk_level"]
                )
            )

            # =================================================
            # MODULE 4
            # INTELLIGENT ALERT SYSTEM
            # =================================================

            alert_system.update_risk_alert(
                risk_result
            )

            # =================================================
            # DRAW MODULE 1
            # =================================================

            if face_detected and landmarks is not None:

                frame = face_detector.draw_landmarks(
                    frame,
                    landmarks
                )

            # -------------------------------------------------
            # Module 1 status
            # -------------------------------------------------

            if detection_result.get(
                "is_drowsy",
                False
            ):

                drowsiness_text = "DROWSY"

                drowsiness_color = (
                    0,
                    0,
                    255
                )

            else:

                drowsiness_text = "ALERT"

                drowsiness_color = (
                    0,
                    255,
                    0
                )

            cv2.putText(
                frame,
                f"M1 DROWSINESS: {drowsiness_text}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                drowsiness_color,
                2
            )

            cv2.putText(
                frame,
                f"Drowsiness: {drowsiness_score:.0f}%",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            # =================================================
            # DRAW MODULE 2
            # =================================================

            frame = distraction_detector.draw_results(
                frame,
                distraction_result
            )

            # =================================================
            # DRAW MODULE 3
            # =================================================

            frame = draw_risk_panel(
                frame,
                drowsiness_score,
                distraction_score,
                risk_result
            )

            # =================================================
            # DRAW MODULE 4
            # =================================================

            frame = alert_system.draw_risk_display(
                frame
            )

            # =================================================
            # FPS
            # =================================================

            fps_counter += 1

            elapsed = time.time() - fps_start

            if elapsed >= 1.0:

                current_fps = (
                    fps_counter / elapsed
                )

                fps_counter = 0

                fps_start = time.time()

            cv2.putText(
                frame,
                f"FPS: {current_fps:.1f}",
                (
                    20,
                    config.FRAME_HEIGHT - 20
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            # =================================================
            # Debug terminal output
            # =================================================

            if frame_count % 60 == 0:

                print(
                    f"[FRAME {frame_count}] "
                    f"Drowsiness={drowsiness_score:.1f}% | "
                    f"Distraction={distraction_score:.1f}% | "
                    f"Risk={risk_result['overall_risk_score']:.1f}% | "
                    f"Level={risk_result['risk_level']}"
                )

            # =================================================
            # DISPLAY
            # =================================================

            cv2.imshow(
                "Integrated Driver Safety Monitoring System",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == ord("Q"):

                print("\nStopping integrated system...")

                break

    except KeyboardInterrupt:

        print("\nSystem interrupted by user.")

    except Exception as e:

        print(
            f"\nERROR in integrated system: {e}"
        )

        import traceback

        traceback.print_exc()

    finally:

        # -----------------------------------------------------
        # Cleanup
        # -----------------------------------------------------

        print("\nCleaning up...")

        video_handler.release()

        face_detector.release()

        alert_system.release()

        cv2.destroyAllWindows()

        print("✓ Camera released")
        print("✓ Face detector released")
        print("✓ Alert system released")
        print("✓ Windows closed")

        print("\n" + "=" * 70)
        print("INTEGRATED DRIVER SAFETY SYSTEM STOPPED")
        print(f"Total frames processed: {frame_count}")
        print("=" * 70)


# ---------------------------------------------------------
# Entry point
# ---------------------------------------------------------

if __name__ == "__main__":

    main()