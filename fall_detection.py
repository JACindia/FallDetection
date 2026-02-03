# IMPORT NECESSARY LIBRARIES
from ultralytics import YOLO
import cv2
import numpy as np
import time
from copy import deepcopy
import torch
import os
import requests
from threading import Thread
import math
from collections import deque

# =========================
# TELEGRAM BOT CONFIGURATION
# =========================
TELEGRAM_BOT_TOKEN = "8548372776:AAEgz4mOaDBU8HyrCklRHFHsnxT9U7HtRA0"
TELEGRAM_CHAT_ID = "-5025882106"

def send_telegram_message(message):
    """Send text message to Telegram"""
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        params = {"chat_id": TELEGRAM_CHAT_ID, "text": message}
        response = requests.get(url, params=params, timeout=10)
        if response.status_code == 200:
            print(f"✓ Telegram message sent: {message[:50]}...")
        else:
            print(f"✗ Failed to send message: {response.text}")
    except Exception as e:
        print(f"✗ Telegram error: {e}")

def send_telegram_photo(image_path, caption=""):
    """Send photo to Telegram"""
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
        with open(image_path, 'rb') as photo:
            files = {'photo': photo}
            data = {'chat_id': TELEGRAM_CHAT_ID, 'caption': caption}
            response = requests.post(url, files=files, data=data, timeout=30)
            if response.status_code == 200:
                print(f"✓ Telegram photo sent: {image_path}")
            else:
                print(f"✗ Failed to send photo: {response.text}")
    except Exception as e:
        print(f"✗ Telegram photo error: {e}")

def send_telegram_video(video_path, caption=""):
    """Send video to Telegram"""
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendVideo"
        with open(video_path, 'rb') as video:
            files = {'video': video}
            data = {'chat_id': TELEGRAM_CHAT_ID, 'caption': caption}
            response = requests.post(url, files=files, data=data, timeout=120)
            if response.status_code == 200:
                print(f"✓ Telegram video sent: {video_path}")
            else:
                print(f"✗ Failed to send video: {response.text}")
    except Exception as e:
        print(f"✗ Telegram video error: {e}")

# =========================
# MODELS
# =========================
pose_model = YOLO('yolov8n-pose.pt')
detect_model = YOLO('yolov8m.pt')

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)
pose_model.to(device)
detect_model.to(device)

# =========================
# MULTI-STREAM FALL DETECTION CLASS
# =========================
class FallDetectionStream:
    def __init__(self, rtsp_url, camera_name):
        self.rtsp_url = rtsp_url
        self.camera_name = camera_name
        
        # Stream-specific variables
        self.previous_y_values = None
        self.first_point_threshold = None
        self.second_point_threshold = None
        self.falling_threshold = None
        self.fallen_state = False
        self.MIN_ELAPSED_TIME_THRESHOLD = 8
        self.fall_start_time = None
        self.elapsed_time_states = []
        self.VIDEO_FPS = 10
        self.fall_alerted = False
        
        # Video frame buffers
        self.video_frames_before = deque(maxlen=100)
        self.frozen_video_frames_before = []
        self.video_frames_after = deque(maxlen=150)
        
        self.taking_video = False
        self.last_valid_frame = None
        
        # FIXED: Rule-based thresholds as instance variables
        self.WIDTH_T = 140
        self.HEIGHT_T = 220
        self.Y1_T = 130
        
        # Cooldown for rule-based detection
        self.last_rule_fall_time = 0
        self.RULE_FALL_COOLDOWN = 8
        
        # Folder for this camera
        self.RULE_FALL_FRAME_DIR = f"rule_fallen_frames_{camera_name.replace(' ', '_')}"
        os.makedirs(self.RULE_FALL_FRAME_DIR, exist_ok=True)
        
        self.running = False
        self.thread = None
        self.LYING_MAX_ANGLE = 40.0

    def frame_coordinates(self, frame):
        """Extract y-coordinates from keypoints"""
        if frame.keypoints is None or len(frame.keypoints.xy) == 0:
            return []
        y_values_frame = [keypoint[1].cpu().numpy() for keypoint in frame.keypoints.xy[0]
                         if keypoint[1].cpu().numpy() != 0]
        return y_values_frame

    def calculate_angle_between_points(self, p1, p2):
        """Calculate angle of line from p1 to p2 relative to horizontal"""
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        angle_rad = math.atan2(abs(dy), abs(dx))
        angle_deg = math.degrees(angle_rad)
        return angle_deg

    def get_torso_angle_from_results(self, result):
        """Calculate torso angle using YOLO pose keypoints"""
        try:
            if result.keypoints is None or len(result.keypoints.xy) == 0:
                return None
            kpts = result.keypoints.xy[0]
            shoulder = kpts[5]  # Left shoulder
            hip = kpts[11]      # Left hip
            if shoulder[0] == 0 or hip[0] == 0:
                return None
            angle = self.calculate_angle_between_points(
                (float(shoulder[0]), float(shoulder[1])),
                (float(hip[0]), float(hip[1]))
            )
            return angle
        except:
            return None

    def initialize_thresholds_separate(self):
        """Initialize thresholds using separate stream"""
        print(f"[{self.camera_name}] Initializing thresholds...")
        cap = cv2.VideoCapture(self.rtsp_url)
        if not cap.isOpened():
            return False

        y_history = []
        start_time = time.time()
        frame_count = 0
        
        while len(y_history) < 12 and (time.time() - start_time) < 15:
            ret, frame = cap.read()
            if not ret: 
                time.sleep(0.1)
                continue
                
            results = pose_model(frame, conf=0.3, verbose=False)
            if results and results[0].keypoints is not None:
                y_values = self.frame_coordinates(results[0])
                if len(y_values) >= 6:
                    y_history.extend(y_values[:6])
                    frame_count += 1
            
            time.sleep(0.1)
        
        cap.release()
        
        if len(y_history) < 12:
            print(f"[{self.camera_name}] Insufficient pose data")
            return False
        
        # Calculate thresholds
        self.falling_threshold = (max(y_history) - min(y_history)) * 0.6 + 25
        self.first_point_threshold = np.std(y_history[:6]) * 2.5 + 20
        self.second_point_threshold = np.std(y_history[-6:]) * 2.5 + 20
        
        print(f"[{self.camera_name}] Thresholds: fall={self.falling_threshold:.0f}, "
              f"p1={self.first_point_threshold:.0f}, p2={self.second_point_threshold:.0f}")
        return True

    def save_fall_frame(self, frame, prefix="fall_frame"):
        timestamp = int(time.time())
        output_path = f"{self.camera_name}_{prefix}_{timestamp}.jpg"
        cv2.imwrite(output_path, frame)
        caption = f"🚨 FALL DETECTED!\n📹 {self.camera_name}\n🕐 {time.ctime()}"
        send_telegram_photo(output_path, caption)
        return output_path

    def check_falling(self, y_values, result):
        if self.previous_y_values is None or len(y_values) < 6:
            self.previous_y_values = y_values
            return

        first_diff = abs(self.previous_y_values[0] - y_values[0])
        second_diff = abs(self.previous_y_values[5] - y_values[5])
        height_span = max(y_values) - min(y_values)
        
        angle = self.get_torso_angle_from_results(result)
        angle_str = f"{angle:.0f}°" if angle else "N/A"

        print(f"[{self.camera_name}] H:{height_span:.0f} D1:{first_diff:.0f} D2:{second_diff:.0f} A:{angle_str}")

        # STRICT FALL CONDITIONS
        is_fallen_pose = (self.falling_threshold and height_span <= self.falling_threshold and
                         first_diff <= self.first_point_threshold and 
                         second_diff <= self.second_point_threshold and
                         angle and angle <= self.LYING_MAX_ANGLE)

        if is_fallen_pose:
            if not self.fallen_state:
                self.fallen_state = True
                self.taking_video = True
                self.fall_start_time = time.time()
                print(f"[{self.camera_name}] 🚨 FALL DETECTED | T={self.fall_start_time}")
            self.check_falling_time()
        else:
            if self.fallen_state and (time.time() - (self.fall_start_time or 0)) > 12:
                self.reset_fall_state()
            elif angle and angle > self.LYING_MAX_ANGLE + 10:
                self.reset_fall_state()

        self.previous_y_values = y_values

    def check_falling_time(self):
        if self.fall_start_time and (time.time() - self.fall_start_time) >= self.MIN_ELAPSED_TIME_THRESHOLD:
            duration = time.time() - self.fall_start_time
            if not self.fall_alerted:
                self.fall_alerted = True
                message = f"🚨 FALL CONFIRMED!\n📹 {self.camera_name}\n⏱️ {duration:.1f}s"
                send_telegram_message(message)
                if self.last_valid_frame is not None:
                    self.save_fall_frame(self.last_valid_frame)

    def reset_fall_state(self):
        self.fallen_state = False
        self.taking_video = False
        self.fall_start_time = None
        self.fall_alerted = False
        self.frozen_video_frames_before = []
        self.video_frames_after.clear()

    def save_video_clip(self):
        if not self.frozen_video_frames_before or len(self.video_frames_after) < 50:
            return
        
        clip_frames = list(self.frozen_video_frames_before)[-90:] + list(self.video_frames_after)
        timestamp = int(time.time())
        output_path = f"{self.camera_name}_fall_{timestamp}.mp4"
        
        h, w = clip_frames[0].shape[:2]
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), 
                             self.VIDEO_FPS, (w, h))
        
        for frame in clip_frames:
            if frame is not None:
                out.write(frame)
        out.release()
        
        caption = f"📹 FALL VIDEO\n{self.camera_name}\n{time.ctime()}"
        send_telegram_video(output_path, caption)

    # FIXED: Now uses self.WIDTH_T, self.HEIGHT_T, self.Y1_T
    def is_fallen_box(self, x1, y1, x2, y2):
        """Rule-based fall detection"""
        width = x2 - x1
        height = y2 - y1
        return (width > self.WIDTH_T and height < self.HEIGHT_T and y1 > self.Y1_T)

    def apply_rule_based_detection(self, frame, frame_count):
        """Apply rule-based detection - FIXED variable references"""
        current_time = time.time()
        if current_time - self.last_rule_fall_time < self.RULE_FALL_COOLDOWN:
            return frame, False
        
        results = detect_model(frame, classes=[0], conf=0.4, verbose=False)
        
        if results and results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            
            for i, box in enumerate(boxes):
                if confs[i] > 0.5:
                    x1, y1, x2, y2 = box.astype(int)
                    
                    # FIXED: Use self.WIDTH_T etc.
                    if self.is_fallen_box(x1, y1, x2, y2):
                        label = "🚨FALLEN"
                        color = (0, 0, 255)
                        
                        output_path = os.path.join(self.RULE_FALL_FRAME_DIR,
                            f"rule_fall_{int(current_time)}_{frame_count:06d}.jpg")
                        cv2.imwrite(output_path, frame)
                        
                        message = (f"🚨 RULE FALL!\n📹 {self.camera_name}\n"
                                  f"W:{x2-x1} H:{y2-y1} Y1:{y1}\n"
                                  f"Thresholds: W>{self.WIDTH_T} H<{self.HEIGHT_T} Y>{self.Y1_T}")
                        send_telegram_message(message)
                        send_telegram_photo(output_path, f"Rule FALL\n{self.camera_name}")
                        
                        self.last_rule_fall_time = current_time
                    else:
                        label = "OK"
                        color = (0, 255, 0)
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{label} {confs[i]:.1f}", (x1, max(10, y1-10)),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame, False

    def start(self):
        if self.initialize_thresholds_separate():
            self.running = True
            self.thread = Thread(target=self.process_stream, daemon=True)
            self.thread.start()
            print(f"[{self.camera_name}] ✅ Started")

    def process_stream(self):
        print(f"[{self.camera_name}] Streaming...")
        try:
            results = pose_model(self.rtsp_url, show=False, conf=0.3, stream=True, device=device)
            frame_count = 0
            
            for r in results:
                if not self.running:
                    break
                
                frame_count += 1
                self.last_valid_frame = r.orig_img.copy()
                
                # Always buffer pre-fall frames
                self.video_frames_before.append(r.orig_img.copy())
                
                # FALL VIDEO COLLECTION
                if self.taking_video:
                    if not self.frozen_video_frames_before:
                        self.frozen_video_frames_before = list(self.video_frames_before)
                    self.video_frames_after.append(r.orig_img.copy())
                    
                    if len(self.video_frames_after) >= 120 and self.fall_alerted:
                        self.save_video_clip()
                        self.reset_fall_state()
                
                # POSE FALL DETECTION
                y_values = self.frame_coordinates(r)
                if len(y_values) >= 6:
                    self.check_falling(y_values, r)
                
                # RULE-BASED FALL
                display_frame, _ = self.apply_rule_based_detection(self.last_valid_frame.copy(), frame_count)
                
                # STATUS OVERLAY
                status = "🚨 FALL" if self.fallen_state else "✅ OK"
                color = (0, 0, 255) if self.fallen_state else (0, 255, 0)
                cv2.putText(display_frame, f"{status} | F:{len(self.video_frames_before)}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                cv2.imshow(f"{self.camera_name}", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except Exception as e:
            print(f"[{self.camera_name}] ERROR: {e}")
        finally:
            cv2.destroyWindow(f"{self.camera_name}")
            self.reset_fall_state()

    def stop(self):
        self.running = False

# =========================
# MAIN EXECUTION
# =========================
if __name__ == "__main__":
    print("="*70)
    print("🔥 FIXED MULTI-CAMERA FALL DETECTION")
    print("✅ No more NameError - all variables properly scoped")
    print("="*70)
    
    rtsp_streams = []
    print("\n📹 RTSP URLs (one per line, 'done' to finish):")
    
    count = 1
    while True:
        url = input(f"RTSP {count}: ").strip()
        if url.lower() == 'done':
            break
        if url.startswith('rtsp://'):
            name = input(f"  Name [Cam{count}]: ").strip() or f"Cam{count}"
            rtsp_streams.append({"url": url, "name": name})
            print(f"  ✓ {name}")
        count += 1
    
    if not rtsp_streams:
        print("❌ No cameras")
        exit()
    
    streams = []
    for config in rtsp_streams:
        stream = FallDetectionStream(config["url"], config["name"])
        stream.start()
        streams.append(stream)
        time.sleep(2)
    
    send_telegram_message(f"✅ {len(streams)} cameras ACTIVE")
    
    try:
        while any(s.running for s in streams):
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n🛑 Stopping...")
    
    for stream in streams:
        stream.stop()
    cv2.destroyAllWindows()
    print("✅ Done!")
# =========================
# END OF FILE