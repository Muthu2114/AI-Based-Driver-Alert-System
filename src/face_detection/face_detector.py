"""
Real-time Face Landmarker using MediaPipe Tasks API.

Uses the MediaPipe Face Landmarker .task model to detect
real facial landmarks from webcam/video frames.
"""

import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class FaceDetector:
    """Detect real facial landmarks using MediaPipe Face Landmarker."""

    # =========================================================
    # MediaPipe landmark indices
    # =========================================================

    LEFT_EYE_INDICES = [
        362, 385, 387, 263, 373, 380
    ]

    RIGHT_EYE_INDICES = [
        33, 160, 158, 133, 153, 144
    ]

    MOUTH_INDICES = [
        61, 185, 40, 39,
        37, 0, 267, 269,
        270, 409, 291, 375,
        321, 405, 314, 17,
        84, 181, 91, 146
    ]

    MOUTH_TOP = [13]
    MOUTH_BOTTOM = [14]

    FACE_OUTLINE = [
        10, 338, 297, 332, 284, 251,
        389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127,
        162, 21, 54, 103, 67, 109
    ]

    # =========================================================
    # INITIALIZATION
    # =========================================================

    def __init__(
        self,
        detection_confidence=0.5,
        tracking_confidence=0.5
    ):
        """Initialize MediaPipe Face Landmarker."""

        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence

        # -----------------------------------------------------
        # Find project root
        # -----------------------------------------------------

        project_root = Path(__file__).resolve().parents[2]

        # -----------------------------------------------------
        # Exact model location
        # -----------------------------------------------------

        self.model_path = (
            project_root
            / "models"
            / "face_landmarker.task"
        ).resolve()

        print(
            f"Face Landmarker model: {self.model_path}"
        )

        # -----------------------------------------------------
        # Check that model really exists
        # -----------------------------------------------------

        if not self.model_path.is_file():
            raise FileNotFoundError(
                "\nFace Landmarker model was not found.\n"
                f"Expected location:\n{self.model_path}\n\n"
                "Make sure face_landmarker.task is inside "
                "the project's models folder."
            )

        print("✓ Face Landmarker model found")

        # -----------------------------------------------------
        # MediaPipe BaseOptions
        # -----------------------------------------------------

        base_options = python.BaseOptions(
            model_asset_path=str(self.model_path)
        )

        # -----------------------------------------------------
        # Face Landmarker options
        # -----------------------------------------------------

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,

            running_mode=vision.RunningMode.VIDEO,

            num_faces=1,

            min_face_detection_confidence=(
                detection_confidence
            ),

            min_face_presence_confidence=(
                detection_confidence
            ),

            min_tracking_confidence=(
                tracking_confidence
            ),

            output_face_blendshapes=False,

            output_facial_transformation_matrixes=False
        )

        # -----------------------------------------------------
        # Create Face Landmarker
        # -----------------------------------------------------

        print("Creating MediaPipe Face Landmarker...")

        self.face_landmarker = (
            vision.FaceLandmarker.create_from_options(
                options
            )
        )

        print("✓ Face Landmarker initialized")

        # -----------------------------------------------------
        # Internal state
        # -----------------------------------------------------

        self.last_landmarks = None
        self.last_face = None
        self.last_eyes = []

        self.timestamp_ms = 0

    # =========================================================
    # MAIN DETECTION
    # =========================================================

    def detect(self, frame):
        """
        Detect a face and return real facial landmarks.

        Args:
            frame: OpenCV BGR image.

        Returns:
            Dictionary containing detection information.
        """

        try:

            if frame is None:
                return self._empty_result()

            height, width = frame.shape[:2]

            # -------------------------------------------------
            # BGR -> RGB
            # -------------------------------------------------

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # -------------------------------------------------
            # Convert to MediaPipe Image
            # -------------------------------------------------

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # -------------------------------------------------
            # Increase timestamp
            # -------------------------------------------------

            self.timestamp_ms += 1

            # -------------------------------------------------
            # Detect face landmarks
            # -------------------------------------------------

            result = (
                self.face_landmarker.detect_for_video(
                    mp_image,
                    self.timestamp_ms
                )
            )

            # -------------------------------------------------
            # No face detected
            # -------------------------------------------------

            if not result.face_landmarks:

                self.last_landmarks = None
                self.last_face = None
                self.last_eyes = []

                return self._empty_result()

            # -------------------------------------------------
            # First detected face
            # -------------------------------------------------

            face = result.face_landmarks[0]

            # -------------------------------------------------
            # Convert landmarks to NumPy
            # -------------------------------------------------

            landmarks = np.array(
                [
                    [
                        point.x,
                        point.y,
                        point.z
                    ]
                    for point in face
                ],
                dtype=np.float32
            )

            self.last_landmarks = landmarks

            # -------------------------------------------------
            # Face bounding box
            # -------------------------------------------------

            xs = landmarks[:, 0]
            ys = landmarks[:, 1]

            x_min = max(
                0,
                int(np.min(xs) * width)
            )

            y_min = max(
                0,
                int(np.min(ys) * height)
            )

            x_max = min(
                width,
                int(np.max(xs) * width)
            )

            y_max = min(
                height,
                int(np.max(ys) * height)
            )

            face_width = max(
                0,
                x_max - x_min
            )

            face_height = max(
                0,
                y_max - y_min
            )

            self.last_face = (
                x_min,
                y_min,
                face_width,
                face_height
            )

            # -------------------------------------------------
            # Eye bounding boxes
            # -------------------------------------------------

            left_eye = landmarks[
                self.LEFT_EYE_INDICES
            ]

            right_eye = landmarks[
                self.RIGHT_EYE_INDICES
            ]

            self.last_eyes = [
                self._eye_bounding_box(
                    left_eye,
                    width,
                    height
                ),
                self._eye_bounding_box(
                    right_eye,
                    width,
                    height
                )
            ]

            # -------------------------------------------------
            # Return result
            # -------------------------------------------------

            return {
                "face_detected": True,
                "landmarks": landmarks,
                "landmarks_mediapipe": result,
                "face_region": self.last_face,
                "eyes": self.last_eyes
            }

        except Exception as e:

            print(
                f"ERROR: Exception in face detection: {e}"
            )

            return self._empty_result()

    # =========================================================
    # EYE BOUNDING BOX
    # =========================================================

    def _eye_bounding_box(
        self,
        eye_points,
        frame_width,
        frame_height
    ):
        """Calculate eye bounding box."""

        try:

            x_min = int(
                np.min(eye_points[:, 0])
                * frame_width
            )

            y_min = int(
                np.min(eye_points[:, 1])
                * frame_height
            )

            x_max = int(
                np.max(eye_points[:, 0])
                * frame_width
            )

            y_max = int(
                np.max(eye_points[:, 1])
                * frame_height
            )

            return (
                x_min,
                y_min,
                max(1, x_max - x_min),
                max(1, y_max - y_min)
            )

        except Exception:
            return (0, 0, 0, 0)

    # =========================================================
    # EMPTY RESULT
    # =========================================================

    def _empty_result(self):
        """Return empty detection result."""

        return {
            "face_detected": False,
            "landmarks": None,
            "landmarks_mediapipe": None,
            "face_region": None,
            "eyes": []
        }

    # =========================================================
    # LANDMARK ACCESS
    # =========================================================

    def get_left_eye(self, landmarks):
        """Return real left-eye landmarks."""

        if landmarks is None:
            return None

        return landmarks[
            self.LEFT_EYE_INDICES
        ]

    def get_right_eye(self, landmarks):
        """Return real right-eye landmarks."""

        if landmarks is None:
            return None

        return landmarks[
            self.RIGHT_EYE_INDICES
        ]

    def get_mouth(self, landmarks):
        """Return real mouth landmarks."""

        if landmarks is None:
            return None

        return landmarks[
            self.MOUTH_INDICES
        ]

    def get_face_outline(self, landmarks):
        """Return real face-outline landmarks."""

        if landmarks is None:
            return None

        return landmarks[
            self.FACE_OUTLINE
        ]

    # =========================================================
    # HEAD POSITION
    # =========================================================

    def get_head_position(self, landmarks):
        """Estimate basic head position."""

        if landmarks is None:
            return None

        try:

            face_outline = self.get_face_outline(
                landmarks
            )

            centroid = np.mean(
                face_outline,
                axis=0
            )

            nose = landmarks[1]

            head_tilt = (
                nose[0] - centroid[0]
            )

            head_vertical = (
                nose[1] - centroid[1]
            )

            return {
                "centroid": centroid,
                "nose_position": nose,
                "head_tilt": head_tilt,
                "head_vertical": head_vertical
            }

        except Exception:
            return None

    # =========================================================
    # DRAW LANDMARKS
    # =========================================================

    def draw_landmarks(
        self,
        frame,
        landmarks,
        draw_connections=True
    ):
        """Draw facial landmarks on the frame."""

        if landmarks is None:
            return frame

        try:

            height, width = frame.shape[:2]

            # -------------------------------------------------
            # Draw all face landmarks
            # -------------------------------------------------

            for point in landmarks:

                x = int(
                    point[0] * width
                )

                y = int(
                    point[1] * height
                )

                if (
                    0 <= x < width
                    and 0 <= y < height
                ):

                    cv2.circle(
                        frame,
                        (x, y),
                        1,
                        (0, 255, 0),
                        -1
                    )

            # -------------------------------------------------
            # Highlight eye landmarks
            # -------------------------------------------------

            eye_indices = (
                self.LEFT_EYE_INDICES
                + self.RIGHT_EYE_INDICES
            )

            for index in eye_indices:

                point = landmarks[index]

                x = int(
                    point[0] * width
                )

                y = int(
                    point[1] * height
                )

                cv2.circle(
                    frame,
                    (x, y),
                    2,
                    (255, 255, 0),
                    -1
                )

            return frame

        except Exception:
            return frame

    # =========================================================
    # RELEASE
    # =========================================================

    def release(self):
        """Release MediaPipe resources."""

        try:

            if self.face_landmarker is not None:
                self.face_landmarker.close()

        except Exception:
            pass