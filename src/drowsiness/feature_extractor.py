"""
Extract facial features for drowsiness detection.

Calculates:
- Eye Aspect Ratio (EAR)
- Mouth Aspect Ratio (MAR)
- Head movement

MAR is calculated using standard MediaPipe
mouth landmarks for better yawning detection.
"""

import numpy as np


class FeatureExtractor:
    """Extract facial features from face landmarks."""

    # =========================================================
    # DISTANCE
    # =========================================================

    @staticmethod
    def distance(point1, point2):
        """Calculate Euclidean distance between two points."""

        point1 = np.asarray(point1, dtype=np.float32)
        point2 = np.asarray(point2, dtype=np.float32)

        return float(
            np.sqrt(
                np.sum((point1 - point2) ** 2)
            )
        )

    # =========================================================
    # EYE ASPECT RATIO
    # =========================================================

    @staticmethod
    def eye_aspect_ratio(eye_landmarks):
        """
        Calculate Eye Aspect Ratio (EAR).

        Lower EAR means the eyes are more closed.
        """

        if eye_landmarks is None:
            return 0.0

        if len(eye_landmarks) < 6:
            return 0.0

        try:

            # Standard 6-point EAR

            vertical1 = FeatureExtractor.distance(
                eye_landmarks[1],
                eye_landmarks[5]
            )

            vertical2 = FeatureExtractor.distance(
                eye_landmarks[2],
                eye_landmarks[4]
            )

            horizontal = FeatureExtractor.distance(
                eye_landmarks[0],
                eye_landmarks[3]
            )

            if horizontal <= 1e-6:
                return 0.0

            ear = (
                vertical1 + vertical2
            ) / (
                2.0 * horizontal
            )

            if not np.isfinite(ear):
                return 0.0

            return float(
                max(
                    0.0,
                    min(ear, 1.0)
                )
            )

        except Exception:
            return 0.0

    # =========================================================
    # MOUTH ASPECT RATIO
    # =========================================================

    @staticmethod
    def mouth_aspect_ratio(landmarks):
        """
        Calculate Mouth Aspect Ratio (MAR).

        Uses standard MediaPipe Face Mesh landmarks:

        13  -> upper inner lip
        14  -> lower inner lip
        61  -> left mouth corner
        291 -> right mouth corner

        Higher MAR = mouth more open.

        A closed mouth should normally produce
        a relatively small MAR value.
        """

        if landmarks is None:
            return 0.0

        try:

            landmarks = np.asarray(
                landmarks,
                dtype=np.float32
            )

            # MediaPipe face has 468 landmarks.
            if len(landmarks) < 292:
                return 0.0

            # -------------------------------------------------
            # Standard MediaPipe mouth landmarks
            # -------------------------------------------------

            upper_lip = landmarks[13]
            lower_lip = landmarks[14]

            left_corner = landmarks[61]
            right_corner = landmarks[291]

            # -------------------------------------------------
            # Calculate distances
            # -------------------------------------------------

            vertical = FeatureExtractor.distance(
                upper_lip,
                lower_lip
            )

            horizontal = FeatureExtractor.distance(
                left_corner,
                right_corner
            )

            if horizontal <= 1e-6:
                return 0.0

            # -------------------------------------------------
            # MAR
            # -------------------------------------------------

            mar = vertical / horizontal

            if not np.isfinite(mar):
                return 0.0

            # Keep value within sensible range
            mar = max(
                0.0,
                min(float(mar), 2.0)
            )

            return mar

        except Exception as e:

            print(
                f"WARNING: MAR calculation failed: {e}"
            )

            return 0.0

    # =========================================================
    # HEAD MOVEMENT
    # =========================================================

    @staticmethod
    def head_movement_magnitude(
        current_landmarks,
        previous_landmarks
    ):
        """
        Calculate head movement magnitude.
        """

        if (
            current_landmarks is None
            or previous_landmarks is None
        ):
            return 0.0

        try:

            current = np.asarray(
                current_landmarks,
                dtype=np.float32
            )

            previous = np.asarray(
                previous_landmarks,
                dtype=np.float32
            )

            if current.shape != previous.shape:
                return 0.0

            diff = current - previous

            magnitude = np.mean(
                np.sqrt(
                    np.sum(
                        diff ** 2,
                        axis=1
                    )
                )
            )

            if not np.isfinite(magnitude):
                return 0.0

            return float(magnitude)

        except Exception:
            return 0.0

    # =========================================================
    # EXTRACT FEATURES
    # =========================================================

    @staticmethod
    def extract_features(
        landmarks,
        previous_landmarks=None
    ):
        """
        Extract all facial features.

        Returns:
            dict containing:

            left_ear
            right_ear
            avg_ear
            mar
            head_movement
        """

        if landmarks is None:
            return None

        try:

            # Import FaceDetector only for eye indices
            from src.face_detection.face_detector import FaceDetector

            features = {}

            # -------------------------------------------------
            # LEFT EYE
            # -------------------------------------------------

            left_eye = landmarks[
                FaceDetector.LEFT_EYE_INDICES
            ]

            left_ear = (
                FeatureExtractor.eye_aspect_ratio(
                    left_eye
                )
            )

            features["left_ear"] = left_ear

            # -------------------------------------------------
            # RIGHT EYE
            # -------------------------------------------------

            right_eye = landmarks[
                FaceDetector.RIGHT_EYE_INDICES
            ]

            right_ear = (
                FeatureExtractor.eye_aspect_ratio(
                    right_eye
                )
            )

            features["right_ear"] = right_ear

            # -------------------------------------------------
            # AVERAGE EAR
            # -------------------------------------------------

            features["avg_ear"] = (
                left_ear + right_ear
            ) / 2.0

            # -------------------------------------------------
            # MOUTH
            #
            # IMPORTANT:
            # Pass ALL face landmarks so MAR can directly
            # access MediaPipe landmarks 13, 14, 61 and 291.
            # -------------------------------------------------

            features["mar"] = (
                FeatureExtractor.mouth_aspect_ratio(
                    landmarks
                )
            )

            # -------------------------------------------------
            # HEAD MOVEMENT
            # -------------------------------------------------

            if previous_landmarks is not None:

                features["head_movement"] = (
                    FeatureExtractor.head_movement_magnitude(
                        landmarks,
                        previous_landmarks
                    )
                )

            else:

                features["head_movement"] = 0.0

            return features

        except Exception as e:

            print(
                "ERROR: Exception in feature extraction: "
                f"{e}"
            )

            return None