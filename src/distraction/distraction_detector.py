import cv2
from ultralytics import YOLO


class DistractionDetector:
    """
    Module 2 - Intelligent Driver Distraction Detection

    Features:
    - YOLOv8 mobile phone detection
    - Temporal persistence
    - Detection smoothing
    - Distraction confidence score
    - SAFE / WARNING / DISTRACTED classification
    - Bottom-right status panel for clear driver visibility
    """

    PHONE_CLASS_ID = 67

    def __init__(
        self,
        model_path="yolov8n.pt",
        confidence=0.30,
        persistence_frames=12,
        decay_frames=20
    ):
        self.model = YOLO(model_path)

        self.confidence = confidence
        self.persistence_frames = persistence_frames
        self.decay_frames = decay_frames

        # Temporal state
        self.detection_history = []
        self.missed_frames = 0
        self.distraction_score = 0.0

    # ==========================================================
    # PHONE DETECTION
    # ==========================================================

    def detect(self, frame):
        """
        Detect mobile phone and calculate a temporal
        distraction score.
        """

        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            verbose=False
        )

        detections = []

        # ------------------------------------------------------
        # Detect phone in current frame
        # ------------------------------------------------------

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                # COCO class 67 = cell phone
                if class_id != self.PHONE_CLASS_ID:
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                detections.append({
                    "label": "Cell Phone",
                    "confidence": confidence,
                    "box": (x1, y1, x2, y2)
                })

        phone_detected = len(detections) > 0

        # ------------------------------------------------------
        # Maintain detection history
        # ------------------------------------------------------

        self.detection_history.append(phone_detected)

        if len(self.detection_history) > self.persistence_frames:
            self.detection_history.pop(0)

        # ------------------------------------------------------
        # Temporal persistence
        # ------------------------------------------------------

        if phone_detected:

            self.missed_frames = 0

            best_confidence = max(
                d["confidence"]
                for d in detections
            )

            # Increase score based on confidence
            score_increase = 12 + (best_confidence * 8)

            self.distraction_score += score_increase

        else:

            self.missed_frames += 1

            # Gradual score decay
            if self.missed_frames <= self.decay_frames:
                self.distraction_score -= 3
            else:
                self.distraction_score -= 6

        # Keep score between 0 and 100
        self.distraction_score = max(
            0.0,
            min(100.0, self.distraction_score)
        )

        # ------------------------------------------------------
        # Calculate recent detection percentage
        # ------------------------------------------------------

        if self.detection_history:

            recent_detection_ratio = (
                sum(self.detection_history)
                / len(self.detection_history)
            )

        else:

            recent_detection_ratio = 0.0

        # ------------------------------------------------------
        # Driver distraction status
        # ------------------------------------------------------

        if self.distraction_score >= 65:

            status = "DISTRACTED"

        elif (
            self.distraction_score >= 30
            or recent_detection_ratio >= 0.30
        ):

            status = "WARNING"

        else:

            status = "SAFE"

        return {
            "phone_detected": phone_detected,
            "distracted": status == "DISTRACTED",
            "status": status,
            "score": round(self.distraction_score, 1),
            "recent_detection_ratio": round(
                recent_detection_ratio * 100,
                1
            ),
            "detections": detections
        }

    # ==========================================================
    # VISUAL OUTPUT
    # ==========================================================

    def draw_results(self, frame, result):
        """
        Draw phone detection and status information.

        Status panel is placed at the bottom-right so that
        the driver's face and camera view remain visible.
        """

        h, w = frame.shape[:2]

        # ------------------------------------------------------
        # Draw phone bounding boxes
        # ------------------------------------------------------

        for detection in result["detections"]:

            x1, y1, x2, y2 = detection["box"]
            confidence = detection["confidence"]

            # Phone bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                3
            )

            # Phone confidence
            label = f"PHONE {confidence * 100:.0f}%"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2
            )

        # ------------------------------------------------------
        # Determine status
        # ------------------------------------------------------

        status = result["status"]
        score = result["score"]

        if status == "DISTRACTED":

            status_text = "DISTRACTION DETECTED"

        elif status == "WARNING":

            status_text = "DISTRACTION WARNING"

        else:

            status_text = "DRIVER SAFE"

        # ------------------------------------------------------
        # Status colour
        # ------------------------------------------------------

        if status == "SAFE":

            status_color = (0, 255, 0)

        elif status == "WARNING":

            status_color = (0, 165, 255)

        else:

            status_color = (0, 0, 255)

        # ------------------------------------------------------
        # Bottom-right panel
        # ------------------------------------------------------

        panel_width = 430
        panel_height = 135

        panel_x1 = max(
            10,
            w - panel_width - 15
        )

        panel_y1 = max(
            10,
            h - panel_height - 15
        )

        panel_x2 = w - 15
        panel_y2 = h - 15

        # Background
        cv2.rectangle(
            frame,
            (panel_x1, panel_y1),
            (panel_x2, panel_y2),
            (0, 0, 0),
            -1
        )

        # Border
        cv2.rectangle(
            frame,
            (panel_x1, panel_y1),
            (panel_x2, panel_y2),
            (255, 255, 255),
            2
        )

        # ------------------------------------------------------
        # Module title
        # ------------------------------------------------------

        cv2.putText(
            frame,
            "MODULE 2: DRIVER DISTRACTION",
            (panel_x1 + 15, panel_y1 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        # ------------------------------------------------------
        # Status
        # ------------------------------------------------------

        cv2.putText(
            frame,
            status_text,
            (panel_x1 + 15, panel_y1 + 63),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            status_color,
            2
        )

        # ------------------------------------------------------
        # Score
        # ------------------------------------------------------

        cv2.putText(
            frame,
            f"Distraction Score: {score:.0f}%",
            (panel_x1 + 15, panel_y1 + 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        # ------------------------------------------------------
        # Temporal analysis indicator
        # ------------------------------------------------------

        cv2.putText(
            frame,
            "Temporal Analysis: ON",
            (panel_x1 + 15, panel_y1 + 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1
        )

        return frame