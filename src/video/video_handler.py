"""
Video handler for webcam and video file input.
Manages video capture from camera index 0 or video file paths.
"""

import cv2
import sys
from pathlib import Path


class VideoHandler:
    """Handle video input from webcam or video file."""
    
    def __init__(self, video_source=0):
        """
        Initialize video handler.
        
        Args:
            video_source: int (camera index) or str (video file path)
                         Default is 0 for built-in webcam
        """
        self.video_source = video_source
        self.cap = None
        self.is_webcam = False
        self.frame_width = None
        self.frame_height = None
        self.fps = None
        
    def open(self):
        """
        Open video source (webcam or file).
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            if isinstance(self.video_source, int):
                # Webcam input
                self.cap = cv2.VideoCapture(self.video_source)
                self.is_webcam = True
                
                if not self.cap.isOpened():
                    print(f"ERROR: Could not open webcam (camera index {self.video_source})")
                    return False
                    
                print(f"✓ Webcam opened (camera index {self.video_source})")
                
            else:
                # Video file input
                video_path = Path(self.video_source)
                if not video_path.exists():
                    print(f"ERROR: Video file not found: {self.video_source}")
                    return False
                    
                self.cap = cv2.VideoCapture(str(video_path))
                self.is_webcam = False
                
                if not self.cap.isOpened():
                    print(f"ERROR: Could not open video file: {self.video_source}")
                    return False
                    
                print(f"✓ Video file opened: {self.video_source}")
            
            # Get video properties
            self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)
            
            if self.fps == 0:
                self.fps = 30  # Default FPS for webcam
            
            return True
            
        except Exception as e:
            print(f"ERROR: Exception while opening video source: {e}")
            return False
    
    def read(self):
        """
        Read next frame from video source.
        
        Returns:
            tuple: (success: bool, frame: numpy.ndarray or None)
        """
        if self.cap is None:
            return False, None
            
        try:
            ret, frame = self.cap.read()
            return ret, frame
        except Exception as e:
            print(f"ERROR: Exception while reading frame: {e}")
            return False, None
    
    def release(self):
        """Release video capture resource."""
        if self.cap is not None:
            self.cap.release()
            print("✓ Video source released")
    
    def get_properties(self):
        """
        Get video properties.
        
        Returns:
            dict: Dictionary with frame dimensions and FPS
        """
        return {
            "width": self.frame_width,
            "height": self.frame_height,
            "fps": self.fps,
            "is_webcam": self.is_webcam
        }
