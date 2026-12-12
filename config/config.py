"""
Configuration constants and thresholds for the
AI-Based Driver Alert System with ADAS.
"""

# =========================================================
# VIDEO AND CAMERA SETTINGS
# =========================================================

CAMERA_INDEX = 0

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

FPS = 30


# =========================================================
# EYE ASPECT RATIO (EAR) SETTINGS
# =========================================================

# EAR below this value indicates that the eyes are closed.
EAR_THRESHOLD = 0.25

# Number of consecutive frames required to confirm
# that the eyes are closed.
EAR_CONSECUTIVE_FRAMES = 3


# =========================================================
# MOUTH ASPECT RATIO (MAR) SETTINGS
# =========================================================

# MAR above this value indicates significant mouth opening.
#
# Increased from 0.25 to reduce false yawning detection.
MAR_THRESHOLD = 0.55

# Mouth must remain above the MAR threshold for
# several consecutive frames before yawning is detected.
#
# Increased from 3 to 8 to avoid detecting normal
# mouth movements as yawning.
MAR_CONSECUTIVE_FRAMES = 8


# =========================================================
# DROWSINESS DETECTION SETTINGS
# =========================================================

# Number of closed-eye frames used to increase
# drowsiness confidence.
DROWSINESS_FRAMES_THRESHOLD = 15

# Number of frames used to reset the drowsiness state
# when the eyes become open again.
DROWSINESS_RESET_FRAMES = 30


# =========================================================
# HEAD MOVEMENT SETTINGS
# =========================================================

HEAD_MOTION_THRESHOLD = 0.15


# =========================================================
# DISPLAY SETTINGS
# =========================================================

DISPLAY_FONT = "Arial"

DISPLAY_FONT_SIZE = 0.8

TEXT_COLOR = (255, 255, 255)      # White
ALERT_COLOR = (0, 0, 255)         # Red
WARNING_COLOR = (0, 165, 255)     # Orange
NORMAL_COLOR = (0, 255, 0)        # Green


# =========================================================
# ALERT SETTINGS
# =========================================================

ALERT_SOUND_ENABLED = True

ALERT_SOUND_DURATION = 500        # milliseconds


# =========================================================
# TEMPORAL ANALYSIS SETTINGS
# =========================================================

# Number of recent frames maintained for temporal analysis.
TEMPORAL_WINDOW = 10