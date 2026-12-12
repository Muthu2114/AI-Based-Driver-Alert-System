
"""
Module 1: Driver Drowsiness Detection
Real-time webcam monitoring with quantitative evaluation.

Controls:
    N - Record a normal-condition trial
    D - Record a simulated drowsiness trial
    Q - Quit and display evaluation results
"""

import argparse
import cv2
import numpy as np
import time
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config.config import *
from src.video.video_handler import VideoHandler
from src.face_detection.face_detector import FaceDetector
from src.drowsiness.feature_extractor import FeatureExtractor
from src.drowsiness.drowsiness_detector import DrowsinessDetector
from src.alerts.alert_system import AlertSystem


def main():

    # ---------------------------------------------------------
    # 1. Parse arguments
    # ---------------------------------------------------------

    parser = argparse.ArgumentParser(
        description="Driver Drowsiness Detection System - Module 1"
    )

    parser.add_argument(
        "--video",
        type=str,
        default="0",
        help="Video source: 0 for webcam or path to video file"
    )

    args = parser.parse_args()

    try:
        video_source = int(args.video)
    except ValueError:
        video_source = args.video

    # ---------------------------------------------------------
    # 2. Startup information
    # ---------------------------------------------------------

    print("\n" + "=" * 60)
    print("DRIVER DROWSINESS DETECTION - MODULE 1")
    print("=" * 60)
    print("Video Source:", video_source)
    print("\nCONTROLS:")
    print("N - Record NORMAL condition")
    print("D - Record simulated DROWSINESS condition")
    print("Q - Quit and calculate results")
    print("=" * 60)

    # ---------------------------------------------------------
    # 3. Initialize video handler
    # ---------------------------------------------------------

    video_handler = VideoHandler(video_source)

    if not video_handler.open():
        print("ERROR: Failed to open video source")
        return

    # ---------------------------------------------------------
    # 4. Initialize detection components
    # ---------------------------------------------------------

    face_detector = FaceDetector()

    drowsiness_detector = DrowsinessDetector(
        config=sys.modules[__name__]
    )

    alert_system = AlertSystem(
        config=sys.modules[__name__]
    )

    # ---------------------------------------------------------
    # 5. Video properties
    # ---------------------------------------------------------

    props = video_handler.get_properties()

    print("\nFrame Size:", props['width'], "x", props['height'])
    print("Camera FPS:", props['fps'])
    print("Is Webcam:", props['is_webcam'])

    # ---------------------------------------------------------
    # 6. Frame tracking and evaluation variables
    # ---------------------------------------------------------

    frame_count = 0

    fps_start_time = time.time()
    fps_frame_count = 0
    current_fps = 0.0

    previous_landmarks = None

    # Confusion matrix counters
    TP = 0
    TN = 0
    FP = 0
    FN = 0

    skipped_trials = 0

    # Session timing
    session_start_time = time.perf_counter()

    print("\nCamera started. Perform your trials now.")

    # ---------------------------------------------------------
    # 7. Main processing loop
    # ---------------------------------------------------------

    try:

        while True:

            # -------------------------------------------------
            # Read frame
            # -------------------------------------------------

            ret, frame = video_handler.read()

            if not ret or frame is None:

                print("\nERROR: Failed to read frame.")
                break

            frame_count += 1

            # -------------------------------------------------
            # Resize frame
            # -------------------------------------------------

            display_frame = cv2.resize(
                frame,
                (FRAME_WIDTH, FRAME_HEIGHT)
            )

            # -------------------------------------------------
            # Face detection
            # -------------------------------------------------

            detection = face_detector.detect(display_frame)

            face_detected = detection.get(
                'face_detected',
                False
            )

            landmarks = detection.get(
                'landmarks',
                None
            )

            # -------------------------------------------------
            # Feature extraction and drowsiness detection
            # -------------------------------------------------

            detection_result = None

            if face_detected and landmarks is not None:

                features = FeatureExtractor.extract_features(
                    landmarks,
                    previous_landmarks
                )

                if features is not None:

                    detection_result = drowsiness_detector.detect(
                        features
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
            # Get current prediction
            # -------------------------------------------------

            is_drowsy = detection_result.get(
                'is_drowsy',
                False
            )

            # -------------------------------------------------
            # Debug output every 30 frames
            # -------------------------------------------------

            if frame_count % 30 == 0:

                ear = detection_result.get('ear', 0.0)
                mar = detection_result.get('mar', 0.0)

                eyes_closed = detection_result.get(
                    'eyes_closed',
                    False
                )

                yawning = detection_result.get(
                    'yawning',
                    False
                )

                print(
                    f"[FRAME {frame_count}] "
                    f"Face: {face_detected} | "
                    f"EAR: {ear:.3f} | "
                    f"MAR: {mar:.3f} | "
                    f"Eyes Closed: {eyes_closed} | "
                    f"Yawning: {yawning} | "
                    f"Drowsy: {is_drowsy}"
                )

            # -------------------------------------------------
            # Draw status information
            # -------------------------------------------------

            display_frame = alert_system.draw_status_display(
                display_frame,
                detection_result,
                face_detected
            )

            # -------------------------------------------------
            # Draw facial landmarks
            # -------------------------------------------------

            if face_detected and landmarks is not None:

                display_frame = alert_system.draw_landmarks(
                    display_frame,
                    face_detector,
                    landmarks
                )

            # -------------------------------------------------
            # FPS calculation
            # -------------------------------------------------

            elapsed_time = time.time() - fps_start_time

            if elapsed_time > 0:

                current_fps = (
                    fps_frame_count / elapsed_time
                )

            display_frame = alert_system.draw_fps(
                display_frame,
                current_fps
            )

            # -------------------------------------------------
            # Trigger alert
            # -------------------------------------------------

            alert_system.trigger_alert(
                detection_result
            )

            # -------------------------------------------------
            # Display testing instructions
            # -------------------------------------------------

            cv2.putText(
                display_frame,
                "N: Normal | D: Drowsy Trial | Q: Quit",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # -------------------------------------------------
            # Display camera window
            # -------------------------------------------------

            cv2.imshow(
                "Driver Drowsiness Detection - Module 1",
                display_frame
            )

            # -------------------------------------------------
            # FPS tracking
            # -------------------------------------------------

            fps_frame_count += 1

            if time.time() - fps_start_time > 1.0:

                fps_start_time = time.time()
                fps_frame_count = 0

            # -------------------------------------------------
            # Keyboard controls
            # -------------------------------------------------

            key = cv2.waitKey(1) & 0xFF

            # NORMAL CONDITION
            if key == ord('n') or key == ord('N'):

                if face_detected and landmarks is not None:

                    if is_drowsy:
                        FP += 1
                        result = "FALSE POSITIVE"

                    else:
                        TN += 1
                        result = "TRUE NEGATIVE"

                    print("\nNORMAL TRIAL RECORDED")
                    print("Prediction:", "DROWSY" if is_drowsy else "NORMAL")
                    print("Result:", result)

                else:

                    skipped_trials += 1
                    print("\nTrial skipped: Face not detected.")

            # SIMULATED DROWSINESS CONDITION
            elif key == ord('d') or key == ord('D'):

                if face_detected and landmarks is not None:

                    if is_drowsy:
                        TP += 1
                        result = "TRUE POSITIVE"

                    else:
                        FN += 1
                        result = "FALSE NEGATIVE"

                    print("\nDROWSINESS TRIAL RECORDED")
                    print("Prediction:", "DROWSY" if is_drowsy else "NORMAL")
                    print("Result:", result)

                else:

                    skipped_trials += 1
                    print("\nTrial skipped: Face not detected.")

            # QUIT
            elif key == ord('q') or key == ord('Q'):

                print("\nExiting program...")
                break

    # ---------------------------------------------------------
    # 8. Keyboard interruption
    # ---------------------------------------------------------

    except KeyboardInterrupt:

        print("\nProgram interrupted by user.")

    # ---------------------------------------------------------
    # 9. Unexpected error
    # ---------------------------------------------------------

    except Exception as e:

        print("\nERROR:", e)

        import traceback
        traceback.print_exc()

    # ---------------------------------------------------------
    # 10. Final quantitative evaluation
    # ---------------------------------------------------------

    finally:

        print("\nCleaning up resources...")

        total = TP + TN + FP + FN

        accuracy = (
            (TP + TN) / total * 100
            if total > 0 else 0
        )

        precision = (
            TP / (TP + FP) * 100
            if (TP + FP) > 0 else 0
        )

        recall = (
            TP / (TP + FN) * 100
            if (TP + FN) > 0 else 0
        )

        f1_score = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0
        )

        total_time = (
            time.perf_counter() - session_start_time
        )

        average_fps = (
            frame_count / total_time
            if total_time > 0 else 0
        )

        # -----------------------------------------------------
        # Print confusion matrix
        # -----------------------------------------------------

        print("\n" + "=" * 60)
        print("MODULE 1 - QUANTITATIVE EVALUATION")
        print("=" * 60)

        print("\nCONFUSION MATRIX")
        print("-" * 40)

        print("                 Predicted")
        print("              Drowsy    Normal")
        print(f"Actual Drowsy    {TP:<9}{FN}")
        print(f"Actual Normal    {FP:<9}{TN}")

        print("\nCONFUSION MATRIX COUNTS")
        print("True Positive (TP):", TP)
        print("True Negative (TN):", TN)
        print("False Positive (FP):", FP)
        print("False Negative (FN):", FN)

        print("\nPERFORMANCE METRICS")
        print("-" * 40)

        print(f"Total Evaluated Trials: {total}")
        print(f"Accuracy:  {accuracy:.2f}%")
        print(f"Precision: {precision:.2f}%")
        print(f"Recall:    {recall:.2f}%")
        print(f"F1-score:  {f1_score:.2f}%")

        print("\nREAL-TIME PERFORMANCE")
        print("-" * 40)

        print("Total Frames:", frame_count)
        print(f"Total Runtime: {total_time:.2f} seconds")
        print(f"Average FPS: {average_fps:.2f}")
        print("Skipped Trials:", skipped_trials)

        if total == 0:

            print("\nWARNING: No valid evaluation trials recorded.")

        print("\n" + "=" * 60)

        # -----------------------------------------------------
        # Release resources
        # -----------------------------------------------------

        video_handler.release()
        face_detector.release()
        alert_system.release()

        cv2.destroyAllWindows()

        print("Cleanup complete.")
        print("=" * 60)


# -------------------------------------------------------------
# Program entry point
# -------------------------------------------------------------

if __name__ == "__main__":
    main()
