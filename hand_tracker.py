import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import os

class HandTracker:
    def __init__(self):
        model_path = os.path.abspath("hand_landmarker.task")
        if not os.path.exists(model_path):
            model_path = "hand_landmarker.task"
            
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            running_mode=vision.RunningMode.VIDEO
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        
        self.prev_pos = None
        self.prev_time = None
        self.velocity = (0, 0)
        self.max_velocity = 0
        self.session_active = False

    def reset_metrics(self):
        self.max_velocity = 0
        self.velocity = (0, 0)
        self.prev_pos = None
        self.prev_time = None

    def process_frame(self, frame):
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detect with timestamp (required for VIDEO mode)
        timestamp_ms = int(time.time() * 1000)
        detection_result = self.detector.detect_for_video(mp_image, timestamp_ms)
        
        current_pos = None
        is_pinching = False
        
        if detection_result.hand_landmarks:
            hand_landmarks = detection_result.hand_landmarks[0]
            
            h, w, c = frame.shape
            index_tip = hand_landmarks[8]
            thumb_tip = hand_landmarks[4]
            
            cx_idx, cy_idx = int(index_tip.x * w), int(index_tip.y * h)
            cx_thumb, cy_thumb = int(thumb_tip.x * w), int(thumb_tip.y * h)
            
            current_pos = (cx_idx, cy_idx)
            
            # Detect pinch
            distance = np.sqrt((cx_idx - cx_thumb)**2 + (cy_idx - cy_thumb)**2)
            if distance < 40:
                is_pinching = True
            
            # Calculate velocity
            current_time = time.time()
            if self.prev_pos and self.prev_time:
                dt = current_time - self.prev_time
                if dt > 0.001:
                    vx = (current_pos[0] - self.prev_pos[0]) / dt
                    vy = (current_pos[1] - self.prev_pos[1]) / dt
                    self.velocity = (vx, vy)
                    speed = np.sqrt(vx**2 + vy**2)
                    if self.session_active and speed > self.max_velocity:
                        self.max_velocity = speed
            
            self.prev_pos = current_pos
            self.prev_time = current_time
                
        return frame, current_pos, is_pinching, self.velocity

    def __del__(self):
        if hasattr(self, 'detector'):
            self.detector.close()
