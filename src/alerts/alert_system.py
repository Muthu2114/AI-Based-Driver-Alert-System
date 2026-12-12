"""
Module 4 - Intelligent Alert System

Supports:
- Module 1: Driver Drowsiness Monitoring
- Module 4: Intelligent Risk Alert System
- Visual risk alert
- Audio alert for HIGH risk
- Persistent HIGH-risk detection
- Backward compatibility with run_module1.py
"""

import cv2
import numpy as np
from datetime import datetime


class AlertSystem:
    """Manage visual and audio driver-risk alerts."""

    def __init__(self, config):

        self.config = config

        # =====================================================
        # CURRENT ALERT STATE
        # =====================================================

        self.alert_active = False
        self.alert_start_time = None

        # =====================================================
        # MODULE 4 - RISK TRACKING
        # =====================================================

        self.current_risk_level = "LOW"
        self.current_risk_score = 0.0

        # Number of continuous HIGH-risk frames
        self.high_risk_frames = 0
        self.high_risk_threshold = 15

        # Audio cooldown
        self.alert_cooldown_frames = 60

        # Start ready so first HIGH alert can trigger
        # after the persistence threshold
        self.alert_cooldown = self.alert_cooldown_frames

        # =====================================================
        # AUDIO
        # =====================================================

        self.audio_available = self._check_audio()
        self.pygame = None

        if self.audio_available:

            try:

                import pygame

                pygame.mixer.init()
                self.pygame = pygame

            except Exception as e:

                print(
                    f"WARNING: Audio initialization failed: {e}"
                )

                self.audio_available = False

    # =========================================================
    # AUDIO CHECK
    # =========================================================

    def _check_audio(self):

        try:

            import pygame

            return True

        except ImportError:

            return False

    # =========================================================
    # MODULE 4
    # UPDATE RISK ALERT
    # =========================================================

    def update_risk_alert(self, risk_result):

        if risk_result is None:
            return

        # -----------------------------------------------------
        # Get risk level
        # -----------------------------------------------------

        self.current_risk_level = risk_result.get(
            "risk_level",
            "LOW"
        )

        # -----------------------------------------------------
        # Get overall risk score
        # -----------------------------------------------------

        try:

            self.current_risk_score = float(
                risk_result.get(
                    "overall_risk_score",
                    0.0
                )
            )

        except Exception:

            self.current_risk_score = 0.0

        # -----------------------------------------------------
        # HIGH RISK TRACKING
        # -----------------------------------------------------

        if self.current_risk_level == "HIGH":

            self.high_risk_frames += 1

        else:

            self.high_risk_frames = 0

            # Stop active alert when risk becomes lower
            if self.alert_active:

                self.alert_active = False
                self.alert_start_time = None

        # -----------------------------------------------------
        # PERSISTENT HIGH-RISK ALERT
        # -----------------------------------------------------

        if (
            self.current_risk_level == "HIGH"
            and self.high_risk_frames >= self.high_risk_threshold
            and not self.alert_active
            and self.alert_cooldown >= self.alert_cooldown_frames
        ):

            print()
            print("=" * 55)
            print("HIGH DRIVER RISK DETECTED")
            print(
                f"Risk Score: "
                f"{self.current_risk_score:.1f}%"
            )
            print("Audio/Visual Alert Triggered")
            print("=" * 55)

            self.alert_active = True
            self.alert_start_time = datetime.now()

            # Reset cooldown
            self.alert_cooldown = 0

            # Play audio
            if self.audio_available:

                self._play_alert_sound()

        # -----------------------------------------------------
        # COOLDOWN
        # -----------------------------------------------------

        if self.alert_cooldown < self.alert_cooldown_frames:

            self.alert_cooldown += 1

    # =========================================================
    # MODULE 4
    # DRAW RISK DISPLAY
    # =========================================================

    def draw_risk_display(self, frame):

        if frame is None:
            return frame

        h, w = frame.shape[:2]

        # -----------------------------------------------------
        # RISK COLOR
        # -----------------------------------------------------

        if self.current_risk_level == "LOW":

            risk_color = (0, 255, 0)

        elif self.current_risk_level == "MEDIUM":

            risk_color = (0, 165, 255)

        else:

            risk_color = (0, 0, 255)

        # -----------------------------------------------------
        # PANEL POSITION
        # -----------------------------------------------------

        panel_width = 360
        panel_height = 125

        x1 = 15
        y1 = h - panel_height - 20

        x2 = x1 + panel_width
        y2 = h - 20

        # -----------------------------------------------------
        # PANEL BACKGROUND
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
            0.70,
            frame,
            0.30,
            0,
            frame
        )

        # -----------------------------------------------------
        # BORDER
        # -----------------------------------------------------

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            risk_color,
            2
        )

        # -----------------------------------------------------
        # TITLE
        # -----------------------------------------------------

        cv2.putText(
            frame,
            "MODULE 4: INTELLIGENT ALERT",
            (x1 + 12, y1 + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        # -----------------------------------------------------
        # RISK LEVEL
        # -----------------------------------------------------

        cv2.putText(
            frame,
            f"Risk Level : {self.current_risk_level}",
            (x1 + 12, y1 + 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            risk_color,
            2
        )

        # -----------------------------------------------------
        # RISK SCORE
        # -----------------------------------------------------

        cv2.putText(
            frame,
            f"Risk Score : {self.current_risk_score:.1f}%",
            (x1 + 12, y1 + 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        # -----------------------------------------------------
        # ALERT MESSAGE
        # -----------------------------------------------------

        if self.alert_active:

            alert_text = "!!! HIGH RISK - ALERT ACTIVE !!!"
            alert_color = (0, 0, 255)

        elif self.current_risk_level == "MEDIUM":

            alert_text = "WARNING - STAY ALERT"
            alert_color = (0, 165, 255)

        else:

            alert_text = "Driver condition normal"
            alert_color = (0, 255, 0)

        cv2.putText(
            frame,
            alert_text,
            (x1 + 12, y1 + 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            alert_color,
            2
        )

        return frame

    # =========================================================
    # MODULE 1
    # DROWSINESS STATUS DISPLAY
    # =========================================================

    def draw_status_display(
        self,
        frame,
        detection_result,
        face_detected=True
    ):
        """
        Display used by run_module1.py.
        """

        if frame is None:
            return frame

        if detection_result is None:
            detection_result = {}

        # -----------------------------------------------------
        # READ VALUES
        # -----------------------------------------------------

        eyes_closed = detection_result.get(
            "eyes_closed",
            False
        )

        yawning = detection_result.get(
            "yawning",
            False
        )

        is_drowsy = detection_result.get(
            "is_drowsy",
            False
        )

        try:

            drowsiness_confidence = float(
                detection_result.get(
                    "drowsiness_confidence",
                    0.0
                )
            )

        except Exception:

            drowsiness_confidence = 0.0

        drowsiness_percent = max(
            0.0,
            min(
                100.0,
                drowsiness_confidence * 100.0
            )
        )

        # -----------------------------------------------------
        # PANEL
        # -----------------------------------------------------

        x1 = 10
        y1 = 10
        x2 = 340
        y2 = 205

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
            0.65,
            frame,
            0.35,
            0,
            frame
        )

        # -----------------------------------------------------
        # TITLE
        # -----------------------------------------------------

        cv2.putText(
            frame,
            "DRIVER DROWSINESS MONITOR",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            2
        )

        # -----------------------------------------------------
        # FACE
        # -----------------------------------------------------

        face_text = (
            "DETECTED"
            if face_detected
            else "NOT DETECTED"
        )

        face_color = (
            (0, 255, 0)
            if face_detected
            else (0, 0, 255)
        )

        cv2.putText(
            frame,
            f"Face      : {face_text}",
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            face_color,
            1
        )

        # -----------------------------------------------------
        # EYES
        # -----------------------------------------------------

        eye_text = (
            "CLOSED"
            if eyes_closed
            else "OPEN"
        )

        eye_color = (
            (0, 0, 255)
            if eyes_closed
            else (0, 255, 0)
        )

        cv2.putText(
            frame,
            f"Eyes      : {eye_text}",
            (20, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            eye_color,
            1
        )

        # -----------------------------------------------------
        # YAWNING
        # -----------------------------------------------------

        yawn_text = (
            "YES"
            if yawning
            else "NO"
        )

        yawn_color = (
            (0, 165, 255)
            if yawning
            else (0, 255, 0)
        )

        cv2.putText(
            frame,
            f"Yawning   : {yawn_text}",
            (20, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            yawn_color,
            1
        )

        # -----------------------------------------------------
        # DROWSINESS SCORE
        # -----------------------------------------------------

        cv2.putText(
            frame,
            f"Drowsiness: {drowsiness_percent:.1f}%",
            (20, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1
        )

        # -----------------------------------------------------
        # FINAL STATUS
        # -----------------------------------------------------

        if is_drowsy:

            status_text = "DROWSY"
            status_color = (0, 0, 255)

        else:

            status_text = "ALERT"
            status_color = (0, 255, 0)

        cv2.putText(
            frame,
            f"Status    : {status_text}",
            (20, 185),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            status_color,
            2
        )

        return frame

    # =========================================================
    # MODULE 1
    # DRAW FACIAL LANDMARKS
    # =========================================================

    def draw_landmarks(self, frame, *args):
        """
        Flexible landmark drawing function.

        Supports the current run_module1.py call:

            draw_landmarks(
                display_frame,
                face_detector,
                landmarks
            )

        Also supports:

            draw_landmarks(
                display_frame,
                landmarks
            )
        """

        if frame is None:
            return frame

        # -----------------------------------------------------
        # Identify arguments
        # -----------------------------------------------------

        face_detector = None
        landmarks = None

        if len(args) >= 2:

            # Current Module 1 format
            face_detector = args[0]
            landmarks = args[1]

        elif len(args) == 1:

            # Older format
            landmarks = args[0]

        else:

            return frame

        if landmarks is None:
            return frame

        # -----------------------------------------------------
        # BEST OPTION:
        # Use FaceDetector's own drawing function
        # -----------------------------------------------------

        try:

            if (
                face_detector is not None
                and hasattr(
                    face_detector,
                    "draw_landmarks"
                )
            ):

                return face_detector.draw_landmarks(
                    frame,
                    landmarks
                )

        except Exception:
            pass

        # -----------------------------------------------------
        # FALLBACK:
        # Draw landmarks manually
        # -----------------------------------------------------

        try:

            h, w = frame.shape[:2]

            for landmark in landmarks:

                if hasattr(landmark, "x"):

                    x = int(
                        landmark.x * w
                    )

                    y = int(
                        landmark.y * h
                    )

                elif isinstance(
                    landmark,
                    (list, tuple)
                ):

                    x = int(
                        landmark[0] * w
                    )

                    y = int(
                        landmark[1] * h
                    )

                else:

                    continue

                if (
                    0 <= x < w
                    and 0 <= y < h
                ):

                    cv2.circle(
                        frame,
                        (x, y),
                        1,
                        (0, 255, 0),
                        -1
                    )

        except Exception:
            pass

        return frame

    # =========================================================
    # FPS DISPLAY
    # =========================================================

    def draw_fps(self, frame, fps):

        if frame is None:
            return frame

        try:

            fps_value = float(fps)

        except Exception:

            fps_value = 0.0

        cv2.putText(
            frame,
            f"FPS: {fps_value:.1f}",
            (10, 230),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        return frame

    # =========================================================
    # BACKWARD COMPATIBILITY
    # MODULE 1 DROWSINESS ALERT
    # =========================================================

    def trigger_alert(self, detection_result):

        if detection_result is None:
            return

        # Old Module 1 code calls this function.

        is_drowsy = detection_result.get(
            "is_drowsy",
            False
        )

        if is_drowsy:

            risk_result = {
                "risk_level": "HIGH",
                "overall_risk_score": 70.0
            }

            self.update_risk_alert(
                risk_result
            )

    # =========================================================
    # AUDIO ALERT
    # =========================================================

    def _play_alert_sound(self):

        if not self.audio_available:
            return

        if self.pygame is None:
            return

        try:

            sample_rate = 22050
            duration = 0.30
            frequency = 900

            t = np.linspace(
                0,
                duration,
                int(
                    sample_rate *
                    duration
                ),
                endpoint=False
            )

            sound_array = (
                np.sin(
                    2 *
                    np.pi *
                    frequency *
                    t
                ) * 32767
            ).astype(
                np.int16
            )

            # Create stereo audio
            stereo = np.column_stack(
                (
                    sound_array,
                    sound_array
                )
            )

            sound = (
                self.pygame.sndarray
                .make_sound(stereo)
            )

            sound.play()

        except Exception as e:

            print(
                "WARNING: "
                f"Could not play alert sound: {e}"
            )

    # =========================================================
    # RELEASE
    # =========================================================

    def release(self):

        if (
            self.audio_available
            and self.pygame
        ):

            try:

                self.pygame.mixer.quit()

            except Exception:

                pass