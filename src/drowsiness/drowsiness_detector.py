"""
Drowsiness detection using extracted facial features.

Implements:
- Eye closure detection
- Yawning detection
- Temporal analysis
- EAR smoothing
- MAR smoothing
- Rule-based drowsiness detection

For the Review-II prototype, this uses feature-based
rules with temporal analysis.
"""

import numpy as np
from collections import deque


class DrowsinessDetector:
    """Detect drowsiness based on facial features."""

    def __init__(self, config):

        self.config = config

        # =====================================================
        # STATE TRACKING
        # =====================================================

        self.eye_closed_frames = 0
        self.yawning_frames = 0

        self.drowsiness_confidence = 0.0
        self.is_drowsy = False

        # =====================================================
        # TEMPORAL HISTORY
        # =====================================================

        self.ear_history = deque(
            maxlen=config.TEMPORAL_WINDOW
        )

        self.mar_history = deque(
            maxlen=config.TEMPORAL_WINDOW
        )

        self.drowsiness_history = deque(
            maxlen=config.TEMPORAL_WINDOW
        )

        # =====================================================
        # YAWNING SETTINGS
        # =====================================================

        # Number of continuous frames required before
        # displaying YAWNING = YES.
        #
        # This is intentionally higher than the old value
        # to prevent one or two noisy frames from triggering
        # a false yawning result.
        self.yawning_required_frames = 8

        # Use a slightly stricter threshold than the basic
        # configuration threshold.
        #
        # Example:
        # config.MAR_THRESHOLD = 0.25
        # effective threshold = 0.25 * 1.15 = 0.2875
        #
        self.yawning_mar_threshold = max(
            float(config.MAR_THRESHOLD),
            float(config.MAR_THRESHOLD) * 1.15
        )

        # Number of frames used to smooth MAR
        self.mar_smoothing_window = 5

    # =========================================================
    # DETECTION
    # =========================================================

    def detect(self, features):
        """
        Detect drowsiness from facial features.

        Indicators:
        1. Eye closure
        2. Sustained mouth opening / yawning
        3. Temporal behaviour
        """

        if features is None:

            return self._default_result()

        try:

            # =================================================
            # GET RAW FEATURES
            # =================================================

            avg_ear = float(
                features.get(
                    "avg_ear",
                    0.0
                )
            )

            mar = float(
                features.get(
                    "mar",
                    0.0
                )
            )

            # Prevent invalid numerical values
            if not np.isfinite(avg_ear):

                avg_ear = 0.0

            if not np.isfinite(mar):

                mar = 0.0

            # =================================================
            # STORE RAW HISTORY
            # =================================================

            self.ear_history.append(
                avg_ear
            )

            self.mar_history.append(
                mar
            )

            # =================================================
            # SMOOTH MAR
            # =================================================

            recent_mar = list(
                self.mar_history
            )[
                -self.mar_smoothing_window:
            ]

            if len(recent_mar) > 0:

                smoothed_mar = float(
                    np.median(recent_mar)
                )

            else:

                smoothed_mar = mar

            # =================================================
            # RULE 1
            # EYE CLOSURE
            # =================================================

            eyes_closed = (
                avg_ear
                < self.config.EAR_THRESHOLD
            )

            if eyes_closed:

                self.eye_closed_frames += 1

            else:

                self.eye_closed_frames = 0

            # =================================================
            # RULE 2
            # MOUTH OPENING
            # =================================================

            # IMPORTANT:
            # Do NOT immediately call this yawning.
            #
            # First the mouth must remain above the threshold
            # for several consecutive frames.

            mouth_open = (
                smoothed_mar
                > self.yawning_mar_threshold
            )

            if mouth_open:

                self.yawning_frames += 1

            else:

                self.yawning_frames = 0

            # =================================================
            # TEMPORAL ANALYSIS
            # =================================================

            prolonged_closure = (
                self.eye_closed_frames
                >= self.config.EAR_CONSECUTIVE_FRAMES
            )

            prolonged_yawning = (
                self.yawning_frames
                >= self.yawning_required_frames
            )

            # =================================================
            # FINAL YAWNING STATUS
            # =================================================

            # THIS is the important fix.
            #
            # Previously:
            #     yawning = mar > threshold
            #
            # Now:
            #     yawning = sustained mouth opening
            #
            yawning = prolonged_yawning

            # =================================================
            # DROWSINESS CONFIDENCE
            # =================================================

            if prolonged_closure:

                self.drowsiness_confidence = min(
                    1.0,
                    self.eye_closed_frames
                    / self.config.DROWSINESS_FRAMES_THRESHOLD
                )

            elif prolonged_yawning:

                # Yawning alone gives moderate confidence.
                self.drowsiness_confidence = max(
                    self.drowsiness_confidence,
                    0.5
                )

            else:

                # Gradual decrease
                self.drowsiness_confidence = max(
                    0.0,
                    self.drowsiness_confidence - 0.05
                )

            # =================================================
            # FINAL DROWSINESS DECISION
            # =================================================

            self.is_drowsy = (
                self.drowsiness_confidence >= 0.7
            )

            # =================================================
            # STORE DROWSINESS HISTORY
            # =================================================

            self.drowsiness_history.append(
                1.0
                if self.is_drowsy
                else 0.0
            )

            # =================================================
            # RESULT
            # =================================================

            return {

                "is_drowsy":
                    self.is_drowsy,

                "drowsiness_confidence":
                    self.drowsiness_confidence,

                "eyes_closed":
                    eyes_closed,

                "yawning":
                    yawning,

                "prolonged_closure":
                    prolonged_closure,

                "prolonged_yawning":
                    prolonged_yawning,

                "eye_closed_frames":
                    self.eye_closed_frames,

                "yawning_frames":
                    self.yawning_frames,

                "ear":
                    avg_ear,

                "mar":
                    mar,

                "smoothed_mar":
                    smoothed_mar,

                "yawning_threshold":
                    self.yawning_mar_threshold,

                "temporal_alert":
                    self._check_temporal_alert()
            }

        except Exception as e:

            print(
                "ERROR: Exception in drowsiness detection: "
                f"{e}"
            )

            return self._default_result()

    # =========================================================
    # TEMPORAL ALERT
    # =========================================================

    def _check_temporal_alert(self):
        """
        Check whether recent frames indicate
        a concerning drowsiness pattern.
        """

        if len(
            self.drowsiness_history
        ) < 5:

            return False

        recent = list(
            self.drowsiness_history
        )[-5:]

        return sum(recent) >= 3

    # =========================================================
    # DEFAULT RESULT
    # =========================================================

    def _default_result(self):

        return {

            "is_drowsy":
                False,

            "drowsiness_confidence":
                0.0,

            "eyes_closed":
                False,

            "yawning":
                False,

            "prolonged_closure":
                False,

            "prolonged_yawning":
                False,

            "eye_closed_frames":
                0,

            "yawning_frames":
                0,

            "ear":
                0.0,

            "mar":
                0.0,

            "smoothed_mar":
                0.0,

            "yawning_threshold":
                0.0,

            "temporal_alert":
                False
        }

    # =========================================================
    # RESET
    # =========================================================

    def reset(self):

        self.eye_closed_frames = 0
        self.yawning_frames = 0

        self.drowsiness_confidence = 0.0
        self.is_drowsy = False

        self.ear_history.clear()
        self.mar_history.clear()
        self.drowsiness_history.clear()