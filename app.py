import streamlit as st
from streamlit_webrtc import webrtc_streamer, RTCConfiguration, VideoProcessorBase
import cv2
import numpy as np
import av
from physics_engine import ZeroGPhysics
from hand_tracker import HandTracker
import time
import pandas as pd
import datetime
import io

# Page configuration
st.set_page_config(page_title="GestuRehab Pro", layout="wide")

# Custom CSS to fix the video scaling bug and center content
st.markdown("""
    <style>
    .video-container {
        display: flex;
        justify-content: center;
        align-items: center;
        width: 100%;
    }
    video {
        max-width: 100% !important;
        height: auto !important;
        border-radius: 10px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    .stMainBlockContainer {
        padding-top: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🩺 GestuRehab Pro: Hand Therapy Analytics")
st.markdown("""
### Therapist Guide:
1.  **Start Session**: Click 'Start Session' in the sidebar to begin tracking.
3.  **Metrics**: Track Reps and Max Speed in real-time.
4.  **Cursor**: Use the **Red Crosshair** to aim. Highlight windows **Magenta** by swiping over them.
5.  **Export**: End the session to download the clinical data report.
""")

class GestuRehabProcessor(VideoProcessorBase):
    def __init__(self):
        self.hand_tracker = HandTracker()
        self.physics = ZeroGPhysics(640, 480)
        self.last_pinch_time = 0
        self.session_data = []
        self.touched_bodies = set()
        
        # Add windows for therapy
        self.physics.add_object(200, 300, width=100, height=70) # Window 1
        self.physics.add_object(400, 300, width=80, height=120) # Window 2
        
        # Add target zone (Top Left)
        self.target_zone = self.physics.add_target_zone(10, 10, width=200, height=150, zone_id="rehab_goal")
        
        self.frame_count = 0

    def recv(self, frame):
        try:
            img = frame.to_ndarray(format="bgr24")
            img = cv2.flip(img, 1)
            h, w, _ = img.shape
            
            # Sync physics dimensions
            if self.physics.width != w or self.physics.height != h:
                self.physics.width = w
                self.physics.height = h

            # Hand Tracking - Wrap in try-except to prevent total freeze
            current_pos = None
            velocity = (0, 0)
            try:
                img, current_pos, is_pinching, velocity = self.hand_tracker.process_frame(img)
            except Exception as e:
                # Log error to terminal but keep video moving
                pass
            
            # Session Tracking
            if self.hand_tracker.session_active:
                current_time = time.time()
                if current_time - self.physics.last_capture_time > 1.0:
                    self.session_data.append({
                        "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
                        "reps": self.physics.reps,
                        "max_speed": round(self.hand_tracker.max_velocity, 2)
                    })
                    self.physics.last_capture_time = current_time

            # Interaction Logic
            self.touched_bodies = set()
            if current_pos:
                cx, cy = current_pos
                for body in self.physics.objects:
                    dist = np.sqrt((body.position.x - cx)**2 + (body.position.y - cy)**2)
                    if dist < 90:
                        self.touched_bodies.add(id(body))
                        vx, vy = velocity
                        body.velocity = (vx * 0.35, vy * 0.35)

            # Update Physics - use capped dt to prevent teleportation if lagging
            self.physics.update(min(1/30.0, 0.1))

            # Render Target Zone
            overlay = img.copy()
            cv2.rectangle(overlay, (self.target_zone.x, self.target_zone.y), 
                          (self.target_zone.x + self.target_zone.width, self.target_zone.y + self.target_zone.height), 
                          (0, 255, 0), -1)
            cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)
            cv2.putText(img, "TARGET ZONE", (self.target_zone.x + 10, self.target_zone.y + 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Render Precision Cursor (Red Crosshair)
            if current_pos:
                cx, cy = current_pos
                ln = 20
                cv2.line(img, (cx - ln, cy), (cx + ln, cy), (0, 0, 255), 2)
                cv2.line(img, (cx, cy - ln), (cx, cy + ln), (0, 0, 255), 2)
                cv2.circle(img, (cx, cy), 5, (0, 0, 255), -1)

            # Render Objects
            states = self.physics.get_object_states()
            for state in states:
                pts = np.array(state['vertices'], np.int32).reshape((-1, 1, 2))
                if state['id'] in self.touched_bodies:
                    color = (255, 0, 255)
                    thickness = 3
                else:
                    color = (0, 255, 255)
                    thickness = 2
                cv2.fillPoly(img, [pts], color)
                cv2.polylines(img, [pts], True, (255, 255, 255), thickness)
                
            # HUD
            cv2.putText(img, f"REPS: {self.physics.reps}", (w - 150, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(img, f"SPEED: {int(self.hand_tracker.max_velocity)}", (w - 180, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
            
            return av.VideoFrame.from_ndarray(img, format="bgr24")
        except Exception as e:
            # Absolute fallback: return the original frame if everything fails
            return frame
            
        # HUD
        cv2.putText(img, f"REPS: {self.physics.reps}", (w - 150, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(img, f"SPEED: {int(self.hand_tracker.max_velocity)}", (w - 180, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        
        if self.gravity_enabled:
            cv2.putText(img, "GRAVITY: ON", (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

rtc_config = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})

st.sidebar.title("Clinical Dashboard")

# Create a centered layout for the camera - Increased width by ~30%
col1, col2, col3 = st.columns([0.5, 3.5, 0.5])

with col2:
    st.markdown('<div class="video-container">', unsafe_allow_html=True)
    webrtc_ctx = webrtc_streamer(
        key="gestu-rehab",
        video_processor_factory=GestuRehabProcessor,
        rtc_configuration=rtc_config,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)

if webrtc_ctx.video_processor:
    proc = webrtc_ctx.video_processor
    
    # Session Controls
    if not proc.hand_tracker.session_active:
        if st.sidebar.button("▶️ Start Session"):
            proc.hand_tracker.session_active = True
            proc.hand_tracker.reset_metrics()
            proc.physics.reps = 0
            proc.session_data = []
            st.sidebar.success("Session Started")
    else:
        if st.sidebar.button("⏹️ End Session"):
            proc.hand_tracker.session_active = False
            st.sidebar.warning("Session Ended")
            
            if proc.session_data:
                df = pd.DataFrame(proc.session_data)
                csv = df.to_csv(index=False).encode('utf-8')
                st.sidebar.download_button(
                    label="📥 Download Clinical Report",
                    data=csv,
                    file_name=f"rehab_session_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv",
                )

    # Real-time Metrics
    st.sidebar.divider()
    st.sidebar.metric("Repetitions", proc.physics.reps)
    st.sidebar.metric("Max Speed (ROM)", f"{int(proc.hand_tracker.max_velocity)}")
    
    # Reset Simulation
    st.sidebar.divider()
    if st.sidebar.button("Reset Simulation"):
        # We need to clear from space too
        for body in proc.physics.objects:
            for shape in body.shapes:
                proc.physics.space.remove(shape)
            proc.physics.space.remove(body)
        proc.physics.objects = []
        proc.physics.reps = 0
        proc.physics.add_object(200, 300, width=100, height=70)
        proc.physics.add_object(400, 300, width=80, height=120)
