# 🛡️ SmartGuard Pro — AI Behavioral & Safety Vision System

**SmartGuard Pro** is a high-speed, real-time multi-modal computer vision desktop application built with Python, OpenCV, MediaPipe, and YOLOv8. Designed for workplace safety, proctoring, and focus monitoring, it combines facial landmark geometry, pose estimation, motion differencing, and object detection into a modern dark-mode telemetry dashboard.

---

## ✨ Key Features

* **🚨 Emergency Fall Detection:** Uses MediaPipe Pose Landmarker to calculate torso orientation ratios and vertical drop thresholds in real time, triggering instant visual and audible alarms.
* **😴 Drowsiness & Fatigue Monitoring:** Tracks Eye Aspect Ratio (EAR) across consecutive frames to detect prolonged eye closure.
* **🎯 Focus & Attention Tracking:** Estimates horizontal head yaw from facial landmarks to determine whether a subject is actively looking forward.
* **📱 Distraction & Phone Detection:** Integrates **YOLOv8n** (COCO class 67) with frame-skipping and `320px` inference scaling to detect mobile phone usage at high FPS.
* **🗣️ Speech & Conversation Detection:** Monitors Mouth Aspect Ratio (MAR) and rolling variance to detect active talking.
* **🌊 Fast Motion Differencing:** Downscaled grayscale Gaussian frame differencing (`160x120`) for low-overhead movement detection.
* **📸 Automated Evidence & CSV Logging:** Captures timestamped JPEG snapshots (`snapshots_pro/`) and logs telemetry states to `smartguard_pro_log.csv` with a built-in cooldown timer to prevent spam.
* **🎛️ Modular Telemetry Dashboard:** Built with `CustomTkinter`, allowing users to toggle individual AI modules on/off live while monitoring real-time FPS and activity logs.

---

## 🛠️ Tech Stack

* **Computer Vision & AI:** OpenCV (`cv2`), MediaPipe Tasks API (Face & Pose Landmarkers), Ultralytics YOLOv8
* **GUI Framework:** CustomTkinter, Pillow (PIL)
* **Data & Math:** NumPy, Python `csv` & `math`

---

## 🚀 Installation & Setup

**AUTHOR:** 
ADANE GODFRED AMOFAH
GCTU LEVEL 200
