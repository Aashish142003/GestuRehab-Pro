# 🩺 GestuRehab Pro: AI-Powered Hand Therapy

**GestuRehab Pro** is a cutting-edge computer vision application designed to help patients rehabilitate their hands in a gamified, zero-gravity virtual workspace. By tracking index-finger movements in real-time, it provides clinicians with high-precision data on Range of Motion (ROM) and exercise repetitions.

## 🚀 Key Features
- **Zero-G Interaction**: Interact with virtual windows and files in a weightless environment.
- **Target Zone Exercises**: Gamified "Toss and Goal" mechanics to improve hand-eye coordination.
- **Precision Tracking**: Uses MediaPipe to track 21 hand landmarks with high throughput.
- **Clinical Dashboard**: Real-time metrics including **Repetitions** and **Max Velocity (ROM)**.
- **Data Export**: Generate time-stamped CSV reports for medical reviews.

## 🛠️ Technical Stack
- **Frontend**: Streamlit
- **Vision Engine**: MediaPipe Tasks (Hand Landmarker)
- **Physics Engine**: Pymunk
- **Language**: Python 3.10+
- **Data Processing**: Pandas & NumPy

## 📦 Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/GestuRehab-Pro.git
   cd GestuRehab-Pro
   ```

2. **Set up Virtual Environment**:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install streamlit mediapipe pymunk opencv-python numpy streamlit-webrtc pandas av
   ```

4. **Run the Application**:
   ```bash
   streamlit run app.py
   ```

## 📋 Project Documentation
A full project report detailing the system architecture and academic requirements is available in `Project_Report_GestuRehab.md`.

## 🤝 Academic Review
This project was developed for the **2nd Review** of the academic physical therapy and computer vision integration study. It demonstrates theoretical concepts of rigid body dynamics and landmark detection applied to healthcare.

---
*Created by Aashish as part of the GestuRehab initiative.*
