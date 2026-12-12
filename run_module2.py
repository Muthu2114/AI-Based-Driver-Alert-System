
import cv2
import argparse
import os
import csv
import time

from src.distraction.distraction_detector import DistractionDetector


# ==========================================================
# ARGUMENTS
# ==========================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Module 2 - Driver Distraction Detection"
    )

    parser.add_argument(
        "--video", "-v",
        default="0",
        help="Camera index or video file path"
    )

    parser.add_argument(
        "--confidence", "-c",
        type=float,
        default=0.30
    )

    return parser.parse_args()


def get_video_source(source):

    if str(source).isdigit():
        return int(source)

    if os.path.isfile(source):
        return source

    raise FileNotFoundError(
        f"Video source not found: {source}"
    )


# ==========================================================
# METRIC CALCULATION
# ==========================================================

def safe_divide(a, b):

    if b == 0:
        return 0.0

    return a / b


def calculate_metrics(tp, tn, fp, fn):

    total = tp + tn + fp + fn

    accuracy = safe_divide(tp + tn, total) * 100

    precision = safe_divide(tp, tp + fp) * 100

    recall = safe_divide(tp, tp + fn) * 100

    f1_score = safe_divide(
        2 * precision * recall,
        precision + recall
    )

    return accuracy, precision, recall, f1_score


# ==========================================================
# SAVE CSV
# ==========================================================

def save_results(samples):

    filename = "module2_evaluation.csv"

    with open(filename, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Sample",
            "Frame",
            "Actual",
            "Predicted",
            "Status",
            "Distraction Score",
            "Phone Confidence"
        ])

        writer.writerows(samples)

    print(f"\nCSV saved: {filename}")


# ==========================================================
# MAIN
# ==========================================================

def main():

    args = parse_arguments()

    source = get_video_source(args.video)

    print("\n" + "=" * 65)
    print("       MODULE 2 - DRIVER DISTRACTION DETECTION")
    print("=" * 65)

    print(f"Video source: {source}")
    print(f"Confidence: {args.confidence}")

    print("\nKEY INSTRUCTIONS")
    print("---------------------------------------------")
    print("P - Actual phone PRESENT")
    print("N - Actual phone ABSENT")
    print("Q - Quit and calculate results")
    print("---------------------------------------------")

    print("\nLoading YOLOv8...")

    detector = DistractionDetector(
        model_path="yolov8n.pt",
        confidence=args.confidence,
        persistence_frames=12,
        decay_frames=20
    )

    print("YOLOv8 loaded successfully.")

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():

        print("ERROR: Could not open camera/video.")
        return

    print("Camera opened successfully.")

    # ------------------------------------------------------
    # CONFUSION MATRIX
    # ------------------------------------------------------

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    sample_count = 0
    frame_count = 0

    samples = []

    # ------------------------------------------------------
    # REAL-TIME PERFORMANCE VARIABLES
    # ------------------------------------------------------

    fps_values = []
    alert_latencies = []

    previous_status = "SAFE"
    distraction_start_time = None

    # Frame processing timer
    overall_start = time.perf_counter()

    try:

        while True:

            success, frame = cap.read()

            if not success:
                print("\nCould not read frame.")
                break

            frame_count += 1

            # ----------------------------------------------
            # START FRAME TIMER
            # ----------------------------------------------

            frame_start = time.perf_counter()

            # YOLO detection
            result = detector.detect(frame)

            # Draw output
            display_frame = detector.draw_results(
                frame.copy(), result
            )

            # ----------------------------------------------
            # FPS CALCULATION
            # ----------------------------------------------

            frame_end = time.perf_counter()

            frame_time = frame_end - frame_start

            if frame_time > 0:

                current_fps = 1.0 / frame_time

                fps_values.append(current_fps)

            # ----------------------------------------------
            # ALERT LATENCY CALCULATION
            # ----------------------------------------------

            current_status = result["status"]

            # Start timing when phone is first detected
            if (
                result["phone_detected"]
                and distraction_start_time is None
                and previous_status == "SAFE"
            ):

                distraction_start_time = time.perf_counter()

            # Stop timing when DISTRACTED alert appears
            if (
                current_status == "DISTRACTED"
                and distraction_start_time is not None
            ):

                latency = (
                    time.perf_counter()
                    - distraction_start_time
                ) * 1000

                alert_latencies.append(latency)

                distraction_start_time = None

            # Reset if the phone disappears before alert
            if (
                not result["phone_detected"]
                and current_status == "SAFE"
            ):

                distraction_start_time = None

            previous_status = current_status

            # ----------------------------------------------
            # DISPLAY INFORMATION
            # ----------------------------------------------

            phone_text = (
                "PHONE PRESENT"
                if result["phone_detected"]
                else "PHONE ABSENT"
            )

            cv2.putText(
                display_frame,
                f"YOLO: {phone_text}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )

            cv2.putText(
                display_frame,
                f"FPS: {fps_values[-1]:.2f}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display_frame,
                f"Samples: {sample_count}",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display_frame,
                "P: PRESENT | N: ABSENT | Q: QUIT",
                (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            cv2.imshow(
                "Module 2 - Evaluation",
                display_frame
            )

            key = cv2.waitKey(1) & 0xFF

            # ----------------------------------------------
            # QUIT
            # ----------------------------------------------

            if key == ord("q"):
                print("\nEvaluation stopped.")
                break

            # ----------------------------------------------
            # MANUAL GROUND-TRUTH LABEL
            # ----------------------------------------------

            actual = None

            if key == ord("p"):
                actual = 1

            elif key == ord("n"):
                actual = 0

            if actual is not None:

                sample_count += 1

                prediction = (
                    1 if result["phone_detected"] else 0
                )

                # Confusion matrix
                if actual == 1 and prediction == 1:

                    tp += 1
                    outcome = "TP"

                elif actual == 0 and prediction == 0:

                    tn += 1
                    outcome = "TN"

                elif actual == 0 and prediction == 1:

                    fp += 1
                    outcome = "FP"

                else:

                    fn += 1
                    outcome = "FN"

                confidences = [
                    d["confidence"]
                    for d in result["detections"]
                ]

                best_confidence = (
                    max(confidences)
                    if confidences
                    else 0.0
                )

                actual_text = (
                    "PRESENT" if actual == 1 else "ABSENT"
                )

                predicted_text = (
                    "PRESENT" if prediction == 1 else "ABSENT"
                )

                samples.append([
                    sample_count,
                    frame_count,
                    actual_text,
                    predicted_text,
                    result["status"],
                    result["score"],
                    round(best_confidence, 3)
                ])

                print(
                    f"Sample {sample_count}: "
                    f"Actual={actual_text}, "
                    f"Predicted={predicted_text}, "
                    f"Result={outcome}"
                )

    except KeyboardInterrupt:

        print("\nModule 2 interrupted.")

    finally:

        cap.release()
        cv2.destroyAllWindows()

        # --------------------------------------------------
        # TOTAL EXECUTION TIME
        # --------------------------------------------------

        total_time = (
            time.perf_counter() - overall_start
        )

        # --------------------------------------------------
        # CONFUSION MATRIX
        # --------------------------------------------------

        print("\n")
        print("=" * 65)
        print("             MODULE 2 EVALUATION RESULTS")
        print("=" * 65)

        print("\nCONFUSION MATRIX")
        print("---------------------------------------------")
        print("                 Predicted")
        print("              Present   Absent")
        print(f"Actual Present    {tp:<8} {fn}")
        print(f"Actual Absent     {fp:<8} {tn}")

        print("\nCONFUSION MATRIX VALUES")
        print("---------------------------------------------")
        print(f"True Positive  (TP): {tp}")
        print(f"True Negative  (TN): {tn}")
        print(f"False Positive (FP): {fp}")
        print(f"False Negative (FN): {fn}")

        # --------------------------------------------------
        # CLASSIFICATION METRICS
        # --------------------------------------------------

        accuracy, precision, recall, f1_score = (
            calculate_metrics(tp, tn, fp, fn)
        )

        print("\nCLASSIFICATION PERFORMANCE")
        print("---------------------------------------------")
        print(f"Total Samples : {sample_count}")
        print(f"Accuracy      : {accuracy:.2f}%")
        print(f"Precision     : {precision:.2f}%")
        print(f"Recall        : {recall:.2f}%")
        print(f"F1-Score      : {f1_score:.2f}%")

        # --------------------------------------------------
        # REAL-TIME PERFORMANCE
        # --------------------------------------------------

        print("\nREAL-TIME PERFORMANCE")
        print("---------------------------------------------")

        if fps_values:

            average_fps = (
                frame_count / total_time
                if total_time > 0
                else 0.0
            )

            minimum_fps = min(fps_values)
            maximum_fps = max(fps_values)

            print(f"Average FPS : {average_fps:.2f}")
            print(f"Minimum FPS : {minimum_fps:.2f}")
            print(f"Maximum FPS : {maximum_fps:.2f}")

        else:

            print("FPS measurements unavailable.")

        if alert_latencies:

            average_latency = (
                sum(alert_latencies)
                / len(alert_latencies)
            )

            maximum_latency = max(alert_latencies)

            print(
                f"Average Alert Latency: "
                f"{average_latency:.2f} ms"
            )

            print(
                f"Maximum Alert Latency: "
                f"{maximum_latency:.2f} ms"
            )

            print(
                f"Completed Alert Events: "
                f"{len(alert_latencies)}"
            )

        else:

            print("Average Alert Latency: Not measured")
            print("Maximum Alert Latency: Not measured")
            print("No complete DISTRACTED alert events.")

        # --------------------------------------------------
        # SAVE RESULTS
        # --------------------------------------------------

        if samples:

            save_results(samples)

        print("\n" + "=" * 65)
        print("Module 2 completed.")
        print("=" * 65)


if __name__ == "__main__":
    main()
