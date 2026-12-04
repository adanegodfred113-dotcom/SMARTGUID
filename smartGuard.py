"""
SmartGuard Pro - AI Behavioral & Safety Vision System (High-Speed Edition)
Name: Adane Godfred Amofah | Index No: 2526404689
"""

import contextlib
import csv
import math
import os
import sys
import time
import urllib.request
from datetime import datetime
from tkinter import messagebox

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"

import customtkinter as ctk
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image
from ultralytics import YOLO

try:
    import winsound
except ImportError:
    winsound = None

# ---------------- Part 1: Settings & Constants ----------------
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
DISPLAY_WIDTH = 760
DISPLAY_HEIGHT = 570
DELAY_MS = 15
YOLO_SKIP_FRAMES = 4         # Run YOLO every 4th frame for 3x faster FPS
SNAPSHOT_FOLDER = "snapshots_pro"
MODEL_FOLDER = "models"
LOG_FILE = "smartguard_pro_log.csv"
COOLDOWN_SECONDS = 5

FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
POSE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [13, 14, 78, 308]


# ---------------- Part 2: Silence C++ STDERR & Helpers ----------------
@contextlib.contextmanager
def suppress_cpp_stderr():
    """Redirects OS-level file descriptor 2 (C++ STDERR) to devnull during C++ model calls."""
    sys.stderr.flush()
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stderr = os.dup(2)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(old_stderr, 2)
        os.close(devnull)
        os.close(old_stderr)


def ensure_models():
    os.makedirs(MODEL_FOLDER, exist_ok=True)
    face_path = os.path.join(MODEL_FOLDER, "face_landmarker.task")
    pose_path = os.path.join(MODEL_FOLDER, "pose_landmarker_lite.task")

    if not os.path.exists(face_path):
        urllib.request.urlretrieve(FACE_MODEL_URL, face_path)
    if not os.path.exists(pose_path):
        urllib.request.urlretrieve(POSE_MODEL_URL, pose_path)

    return face_path, pose_path


def euclidean_dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def calculate_ear(landmarks, eye_indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
    v1 = euclidean_dist(pts[1], pts[5])
    v2 = euclidean_dist(pts[2], pts[4])
    horiz = euclidean_dist(pts[0], pts[3])
    return (v1 + v2) / (2.0 * max(horiz, 1e-5))


def calculate_mar(landmarks, w, h):
    top = (landmarks[MOUTH[0]].x * w, landmarks[MOUTH[0]].y * h)
    bottom = (landmarks[MOUTH[1]].x * w, landmarks[MOUTH[1]].y * h)
    left = (landmarks[MOUTH[2]].x * w, landmarks[MOUTH[2]].y * h)
    right = (landmarks[MOUTH[3]].x * w, landmarks[MOUTH[3]].y * h)
    return euclidean_dist(top, bottom) / max(euclidean_dist(left, right), 1e-5)


# ---------------- Part 3: High-Speed Multi-Modal AI Engine ----------------
class BehavioralDetector:
    """Combines MediaPipe VIDEO tracking, Motion Diff, and Frame-Skipped YOLOv8."""

    def __init__(self):
        face_model_path, pose_model_path = ensure_models()

        with suppress_cpp_stderr():
            face_options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=face_model_path),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_faces=4,
                min_face_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_options)

            pose_options = mp_vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=pose_model_path),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_poses=2,
                min_pose_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.pose_landmarker = mp_vision.PoseLandmarker.create_from_options(pose_options)

        self.yolo = YOLO("yolov8n.pt")

        self.prev_gray = None
        self.closed_eye_frames = 0
        self.mouth_movement_history = []
        self.frame_counter = 0
        self.cached_phone_boxes = []
        self.last_timestamp_ms = 0

    def analyze_frame(self, frame, enabled_features):
        h, w, _ = frame.shape
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Strictly increasing monotonic timestamp required by MediaPipe VIDEO mode
        now_ms = int(time.perf_counter() * 1000)
        if now_ms <= self.last_timestamp_ms:
            now_ms = self.last_timestamp_ms + 1
        self.last_timestamp_ms = now_ms

        states = {
            "humans": 0,
            "moving": False,
            "eyes_closed": False,
            "focusing": False,
            "talking": False,
            "using_phone": False,
            "fallen": False,
        }

        # --- 1. Fast Motion Detection (Downscaled for speed) ---
        if enabled_features["motion"]:
            small_gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120))
            small_blur = cv2.GaussianBlur(small_gray, (9, 9), 0)
            if self.prev_gray is not None:
                diff = cv2.absdiff(self.prev_gray, small_blur)
                _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                if cv2.countNonZero(thresh) > (160 * 120 * 0.015):
                    states["moving"] = True
            self.prev_gray = small_blur

        # --- 2. Face Landmarker (VIDEO tracking mode) ---
        with suppress_cpp_stderr():
            face_result = self.face_landmarker.detect_for_video(mp_image, now_ms)

        if face_result.face_landmarks:
            states["humans"] = len(face_result.face_landmarks)

            for lms in face_result.face_landmarks:
                xs = [int(lm.x * w) for lm in lms]
                ys = [int(lm.y * h) for lm in lms]
                x1, y1, x2, y2 = max(min(xs), 0), max(min(ys), 0), min(max(xs), w), min(max(ys), h)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 229, 255), 2)

                if enabled_features["eyes"]:
                    avg_ear = (calculate_ear(lms, LEFT_EYE, w, h) + calculate_ear(lms, RIGHT_EYE, w, h)) / 2.0
                    self.closed_eye_frames = self.closed_eye_frames + 1 if avg_ear < 0.21 else 0
                    if self.closed_eye_frames >= 6:
                        states["eyes_closed"] = True

                if enabled_features["talking"]:
                    mar = calculate_mar(lms, w, h)
                    self.mouth_movement_history.append(mar)
                    if len(self.mouth_movement_history) > 12:
                        self.mouth_movement_history.pop(0)
                    mar_var = np.var(self.mouth_movement_history) if len(self.mouth_movement_history) > 4 else 0
                    if mar > 0.35 or mar_var > 0.008:
                        states["talking"] = True

                if enabled_features["focus"]:
                    nose_x = lms[1].x
                    left_cheek_x = lms[234].x
                    right_cheek_x = lms[454].x
                    face_width = max(abs(right_cheek_x - left_cheek_x), 1e-5)
                    yaw_ratio = abs((nose_x - left_cheek_x) / face_width - 0.5)
                    if yaw_ratio < 0.16 and not states["eyes_closed"]:
                        states["focusing"] = True

        # --- 3. Pose Landmarker: Fall Detection ---
        if enabled_features["fall"]:
            with suppress_cpp_stderr():
                pose_result = self.pose_landmarker.detect_for_video(mp_image, now_ms)

            if pose_result.pose_landmarks:
                plms = pose_result.pose_landmarks[0]
                states["humans"] = max(states["humans"], len(pose_result.pose_landmarks))

                avg_shoulder_y = (plms[11].y + plms[12].y) / 2.0
                avg_hip_y = (plms[23].y + plms[24].y) / 2.0
                avg_shoulder_x = (plms[11].x + plms[12].x) / 2.0
                avg_hip_x = (plms[23].x + plms[24].x) / 2.0

                vertical_torso = abs(avg_hip_y - avg_shoulder_y)
                horizontal_torso = abs(avg_hip_x - avg_shoulder_x)

                cv2.line(frame, (int(avg_shoulder_x * w), int(avg_shoulder_y * h)),
                         (int(avg_hip_x * w), int(avg_hip_y * h)), (56, 189, 248), 3)

                if horizontal_torso > vertical_torso * 1.15 and avg_shoulder_y > 0.55:
                    states["fallen"] = True
                    cv2.putText(frame, "FALL DETECTED!", (w // 2 - 130, h // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        # --- 4. YOLOv8 Cell Phone Detection (Frame-Skipped + 320px inference for speed) ---
        if enabled_features["phone"]:
            if self.frame_counter % YOLO_SKIP_FRAMES == 0:
                results = self.yolo(frame, classes=[67], imgsz=320, verbose=False, conf=0.45)
                new_boxes = []
                for r in results:
                    for box in r.boxes:
                        new_boxes.append(tuple(map(int, box.xyxy[0])))
                self.cached_phone_boxes = new_boxes

            for (px1, py1, px2, py2) in self.cached_phone_boxes:
                states["using_phone"] = True
                states["focusing"] = False
                cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 0, 255), 2)
                cv2.putText(frame, "PHONE DETECTED", (px1, max(py1 - 8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        else:
            self.cached_phone_boxes = []

        self.frame_counter += 1
        return frame, states


# ---------------- Part 4: Evidence & Logging ----------------
def save_snapshot(frame, reason="event"):
    os.makedirs(SNAPSHOT_FOLDER, exist_ok=True)
    clean_reason = reason.lower().replace(" ", "_")
    name = datetime.now().strftime(f"{clean_reason}_%Y-%m-%d_%H-%M-%S.jpg")
    path = os.path.join(SNAPSHOT_FOLDER, name)
    cv2.imwrite(path, frame)
    return path


def log_event(event, states, snapshot=""):
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as file:
        writer = csv.writer(file)
        if new_file:
            writer.writerow(["time", "event", "humans", "moving", "eyes_closed",
                             "focusing", "talking", "using_phone", "fallen", "snapshot"])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            event,
            states["humans"],
            states["moving"],
            states["eyes_closed"],
            states["focusing"],
            states["talking"],
            states["using_phone"],
            states["fallen"],
            snapshot,
        ])


# ---------------- Part 5: Modern Dashboard GUI ----------------
class SmartGuardProApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("SMARTDETECT — AI Behavioral & Safety Vision")
        self.geometry("1180x690")
        self.resizable(False, False)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.detector = BehavioralDetector()
        self.camera = None
        self.loop_id = None
        self.current_frame = None
        self.last_snapshot_time = 0
        self.prev_time = time.perf_counter()
        self.last_alert_state = set()

        self._build_ui()

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, height=55, corner_radius=0, fg_color="#111827")
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        ctk.CTkLabel(header, text="SMARTGUARD PRO", font=("Segoe UI", 22, "bold"),
                     text_color="#38bdf8").pack(side="left", padx=20, pady=10)
        self.fps_label = ctk.CTkLabel(header, text="FPS: 0.0", font=("Consolas", 14),
                                      text_color="#94a3b8")
        self.fps_label.pack(side="right", padx=20)

        video_card = ctk.CTkFrame(self, corner_radius=12, fg_color="#0f172a")
        video_card.grid(row=1, column=0, padx=(16, 8), pady=16, sticky="nsew")

        blank_pil = Image.new("RGB", (DISPLAY_WIDTH, DISPLAY_HEIGHT), "#020617")
        self.blank_img = ctk.CTkImage(light_image=blank_pil, dark_image=blank_pil,
                                      size=(DISPLAY_WIDTH, DISPLAY_HEIGHT))
        self.video_label = ctk.CTkLabel(video_card, text="", image=self.blank_img)
        self.video_label.pack(expand=True, padx=10, pady=10)

        sidebar = ctk.CTkFrame(self, corner_radius=12, fg_color="#1e293b")
        sidebar.grid(row=1, column=1, padx=(8, 16), pady=16, sticky="nsew")

        self.status_banner = ctk.CTkLabel(
            sidebar, text="CAMERA OFFLINE", font=("Segoe UI", 16, "bold"),
            fg_color="#334155", text_color="white", corner_radius=8, height=45
        )
        self.status_banner.pack(fill="x", padx=15, pady=(15, 10))

        btn_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        btn_frame.pack(fill="x", padx=15, pady=5)
        self.start_btn = ctk.CTkButton(btn_frame, text="Start Camera", font=("Segoe UI", 13, "bold"),
                                       fg_color="#0284c7", hover_color="#0369a1", command=self.toggle_camera)
        self.start_btn.pack(side="left", expand=True, fill="x", padx=(0, 4))

        ctk.CTkButton(btn_frame, text="Snapshot", font=("Segoe UI", 13, "bold"),
                      fg_color="#475569", hover_color="#334155", command=self.manual_snapshot
                      ).pack(side="right", expand=True, fill="x", padx=(4, 0))

        ctk.CTkLabel(sidebar, text="LIVE BEHAVIOR TELEMETRY", font=("Segoe UI", 12, "bold"),
                     text_color="#94a3b8").pack(anchor="w", padx=15, pady=(12, 4))

        badge_grid = ctk.CTkFrame(sidebar, fg_color="#0f172a", corner_radius=8)
        badge_grid.pack(fill="x", padx=15, pady=4)

        self.badges = {}
        badge_defs = [
            ("moving", "Motion"),
            ("eyes_closed", "Eyes Closed"),
            ("focusing", "Focusing"),
            ("talking", "Talking"),
            ("using_phone", "Phone Use"),
            ("fallen", "Fall Alert"),
        ]
        for idx, (key, title) in enumerate(badge_defs):
            lbl = ctk.CTkLabel(badge_grid, text=title, font=("Segoe UI", 12, "bold"),
                               fg_color="#1e293b", text_color="#64748b", corner_radius=6, width=145, height=30)
            lbl.grid(row=idx // 2, column=idx % 2, padx=6, pady=5)
            self.badges[key] = lbl

        ctk.CTkLabel(sidebar, text="ACTIVE AI MODULES", font=("Segoe UI", 12, "bold"),
                     text_color="#94a3b8").pack(anchor="w", padx=15, pady=(12, 4))

        self.toggles = {
            "motion": ctk.BooleanVar(value=True),
            "eyes": ctk.BooleanVar(value=True),
            "focus": ctk.BooleanVar(value=True),
            "talking": ctk.BooleanVar(value=True),
            "phone": ctk.BooleanVar(value=True),
            "fall": ctk.BooleanVar(value=True),
        }
        toggle_labels = [
            ("motion", "Movement Detection"),
            ("eyes", "Closed Eyes (Drowsiness)"),
            ("focus", "Focus & Attention Tracking"),
            ("talking", "Talking / Conversation"),
            ("phone", "Cell Phone Detection (YOLO)"),
            ("fall", "Fall Emergency Detection"),
        ]
        for key, text in toggle_labels:
            ctk.CTkSwitch(sidebar, text=text, variable=self.toggles[key],
                          font=("Segoe UI", 12)).pack(anchor="w", padx=18, pady=2)

        self.guard_on = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(sidebar, text="Guard Auto-Record & Beep", variable=self.guard_on,
                      progress_color="#ef4444", font=("Segoe UI", 12, "bold")
                      ).pack(anchor="w", padx=18, pady=(8, 4))

        ctk.CTkLabel(sidebar, text="ACTIVITY LOG", font=("Segoe UI", 12, "bold"),
                     text_color="#94a3b8").pack(anchor="w", padx=15, pady=(8, 2))
        self.log_box = ctk.CTkTextbox(sidebar, height=130, font=("Consolas", 11),
                                      fg_color="#0f172a", text_color="#e2e8f0")
        self.log_box.pack(fill="both", expand=True, padx=15, pady=(0, 15))

    def toggle_camera(self):
        if self.camera is None:
            self.start_camera()
        else:
            self.stop_camera()

    def start_camera(self):
        self.camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(CAMERA_INDEX)
        if not self.camera.isOpened():
            self.camera = None
            messagebox.showerror("Camera Error", "Could not open webcam. Check permissions or CAMERA_INDEX.")
            return

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.start_btn.configure(text="Stop Camera", fg_color="#dc2626", hover_color="#b91c1c")
        self.add_log("System armed — Camera started")
        self.update_frame()

    def stop_camera(self):
        if self.loop_id is not None:
            self.after_cancel(self.loop_id)
            self.loop_id = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None

        self.start_btn.configure(text="Start Camera", fg_color="#0284c7", hover_color="#0369a1")
        self.status_banner.configure(text="CAMERA OFFLINE", fg_color="#334155")
        self.video_label.configure(image=self.blank_img)
        self.add_log("Camera stopped")

    def update_frame(self):
        ok, frame = self.camera.read()
        if ok:
            frame = cv2.flip(frame, 1)
            if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

            enabled = {k: v.get() for k, v in self.toggles.items()}
            annotated, states = self.detector.analyze_frame(frame, enabled)
            self.current_frame = annotated

            self.update_telemetry(states, annotated)

            now = time.perf_counter()
            fps = 1.0 / max(now - self.prev_time, 1e-5)
            self.prev_time = now
            self.fps_label.configure(text=f"FPS: {fps:.1f}")

            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img,
                                   size=(DISPLAY_WIDTH, DISPLAY_HEIGHT))
            self.video_label.configure(image=ctk_img)
            self.video_label.image = ctk_img

        self.loop_id = self.after(DELAY_MS, self.update_frame)

    def update_telemetry(self, states, frame):
        if states["fallen"]:
            self.status_banner.configure(text="EMERGENCY: FALL DETECTED", fg_color="#dc2626")
        elif states["humans"] > 0:
            self.status_banner.configure(text=f"ACTIVE SUBJECTS: {states['humans']}", fg_color="#0284c7")
        else:
            self.status_banner.configure(text="ALL CLEAR — MONITORING", fg_color="#15803d")

        active_colors = {
            "moving": "#0ea5e9",
            "eyes_closed": "#f59e0b",
            "focusing": "#10b981",
            "talking": "#8b5cf6",
            "using_phone": "#ec4899",
            "fallen": "#ef4444",
        }
        current_alerts = set()

        for key, badge in self.badges.items():
            if states[key]:
                badge.configure(fg_color=active_colors[key], text_color="white")
                if key in ("eyes_closed", "using_phone", "fallen", "talking"):
                    current_alerts.add(key)
            else:
                badge.configure(fg_color="#1e293b", text_color="#64748b")

        new_events = current_alerts - self.last_alert_state
        if new_events:
            event_str = ", ".join(e.replace("_", " ").upper() for e in new_events)
            self.add_log(f"Detected: {event_str}")

            if self.guard_on.get() and (time.time() - self.last_snapshot_time > COOLDOWN_SECONDS):
                path = save_snapshot(frame, reason=list(new_events)[0])
                self.last_snapshot_time = time.time()
                log_event(event_str, states, path)
                self.add_log(f"Saved evidence: {os.path.basename(path)}")
                if winsound and ("fallen" in new_events or "eyes_closed" in new_events):
                    winsound.Beep(1200, 250)

        self.last_alert_state = current_alerts

    def manual_snapshot(self):
        if self.current_frame is None:
            messagebox.showinfo("No Feed", "Start the camera before taking a snapshot.")
            return
        path = save_snapshot(self.current_frame, reason="manual")
        self.add_log(f"Manual snapshot: {os.path.basename(path)}")

    def add_log(self, text):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_box.insert("0.0", f"[{timestamp}] {text}\n")

    def on_close(self):
        if self.camera is not None:
            self.stop_camera()
        self.destroy()


if __name__ == "__main__":
    app = SmartGuardProApp()
    app.mainloop()