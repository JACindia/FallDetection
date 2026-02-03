#!/usr/bin/env python3
# =========================
# FALL DETECTION ON VIDEO FOLDER (POSE + RELATIVE BBOX)
# - Detects person lying horizontally as fall (including horizontal falls)
# - Rejects bending / picking something up
# - Uses torso angle + hip vertical position + relative bbox aspect ratio
# - Relative thresholds work across different resolutions. [web:46]
# - No bounding boxes drawn on output
# - Headless safe: no cv2.imshow
# - Saves fallen frames as annotated images
# - Sends fallen frame to Telegram with filename in caption
# =========================

from ultralytics import YOLO
import cv2
import numpy as np
import time
import os
import math
import requests
import torch
from copy import deepcopy

# =========================
# TELEGRAM CONFIG - set these
# =========================
TELEGRAM_BOT_TOKEN = "8548372776:AAEgz4mOaDBU8HyrCklRHFHsnxT9U7HtRA0"
TELEGRAM_CHAT_ID = "-5025882106"


def send_telegram_photo(image_path, caption=""):
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
        with open(image_path, 'rb') as photo:
            files = {'photo': photo}
            data = {'chat_id': TELEGRAM_CHAT_ID, 'caption': caption}
            response = requests.post(url, files=files, data=data, timeout=30)
        if response.status_code == 200:
            print("✓ Telegram image sent:", image_path)
        else:
            print("✗ Telegram send failed:", response.text)
    except Exception as e:
        print("✗ Telegram error:", e)


# =========================
# MODELS (ensure model files/weights paths are correct)
# =========================
pose_model = YOLO("yolo models/yolov8n-pose.pt")   # pose weights
detect_model = YOLO("yolov8m.pt")                  # detect weights

device = "cuda" if torch.cuda.is_available() else "cpu"
pose_model.to(device)
detect_model.to(device)
print("Using device:", device)


# =========================
# CUSTOMIZATION - set folders
# =========================
VIDEO_INPUT_FOLDER = r"C:\Users\User\Downloads\Telegram Desktop\fall-detection\sample"  # <-- change to your video folder
OUTPUT_FOLDER = "fallen_output"                                # <-- output folder for fallen frames

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv")


# =========================
# HELPERS
# =========================
def extract_y_values(result):
    if result.keypoints is None or len(result.keypoints.xy) == 0:
        return []
    y_vals = []
    for kp in result.keypoints.xy[0]:
        y = kp[1].cpu().numpy()
        if y != 0:
            y_vals.append(y)
    return y_vals


def calculate_angle(p1, p2):
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    angle = math.degrees(math.atan2(abs(dy), abs(dx)))
    return angle


def torso_angle(result):
    try:
        if result.keypoints is None:
            return None
        pts = result.keypoints.xy[0]
        shoulder = pts[5]
        hip = pts[11]
        if shoulder[0] == 0 or hip[0] == 0:
            return None
        return calculate_angle(
            (float(shoulder[0]), float(shoulder[1])),
            (float(hip[0]), float(hip[1]))
        )
    except Exception:
        return None


def hip_y_coord(result):
    try:
        if result.keypoints is None:
            return None
        pts = result.keypoints.xy[0]
        hip = pts[11]
        if hip[0] == 0:
            return None
        return float(hip[1])
    except Exception:
        return None


# =========================
# RULE-BASED BBOX CHECK (relative lying detection)
# =========================
# Use aspect ratio and relative floor position so it works for different resolutions. [web:46]
ASPECT_MIN_LYING = 1.7       # width / height > this ⇒ likely lying
FLOOR_RATIO_BBOX = 0.55      # bbox bottom must be below this fraction of image height


def is_fallen_box(x1, y1, x2, y2, frame_h):
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    aspect = width / float(height)
    y2_ratio = y2 / float(frame_h)

    # Lying if wide and low in the frame
    return (aspect >= ASPECT_MIN_LYING) and (y2_ratio >= FLOOR_RATIO_BBOX)


# Pose-based thresholds
POSE_ANGLE_THRESHOLD = 40.0      # a bit relaxed to catch more horizontal torsos
HIPS_FLOOR_RATIO = 0.55          # hip y must be in lower 45% of frame


# =========================
# PROCESS VIDEOS
# =========================
print("📁 Processing videos from:", VIDEO_INPUT_FOLDER)

for filename in sorted(os.listdir(VIDEO_INPUT_FOLDER)):
    if not filename.lower().endswith(VIDEO_EXTENSIONS):
        continue

    video_path = os.path.join(VIDEO_INPUT_FOLDER, filename)
    print("\n=======================================")
    print("Opening video:", filename)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("✗ Could not open video:", video_path)
        continue

    frame_idx = 0
    fall_detected_for_this_video = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break  # end of video

        frame_idx += 1
        h, w = frame.shape[:2]

        # Copy for annotations
        annotated = frame.copy()

        # -----------------------------
        # POSE MODEL (angle + hip height)
        # -----------------------------
        pose_results = pose_model(frame, conf=0.3, verbose=False)[0]
        _ = extract_y_values(pose_results)
        angle = torso_angle(pose_results)
        hip_y = hip_y_coord(pose_results)

        pose_fallen = False
        if angle is not None and hip_y is not None:
            if angle <= POSE_ANGLE_THRESHOLD and hip_y >= HIPS_FLOOR_RATIO * h:
                pose_fallen = True
                print(
                    f"POSE → lying candidate (Angle: {angle:.2f}, hip_y={hip_y:.1f}) "
                    f"on frame {frame_idx}"
                )

        # -----------------------------
        # RULE-BASED MODEL (relative bbox shape)
        # -----------------------------
        rule_fallen = False
        detect_results = detect_model(frame, conf=0.3, classes=[0], verbose=False)[0]

        if detect_results.boxes is not None:
            boxes = detect_results.boxes.xyxy.cpu().numpy()
            for (x1f, y1f, x2f, y2f) in boxes:
                x1, y1, x2, y2 = int(x1f), int(y1f), int(x2f), int(y2f)
                if is_fallen_box(x1, y1, x2, y2, h):
                    rule_fallen = True
                    print(
                        f"RULE → lying bbox {(x1, y1, x2, y2)} "
                        f"(aspect={max(1, x2-x1)/max(1, y2-y1):.2f}) on frame {frame_idx}"
                    )
                    # No bounding-box drawing (clean output)

        # -----------------------------
        # FINAL DECISION
        # FALL if:
        #   - pose_fallen (horizontal + low hip), OR
        #   - rule_fallen (wide, low bbox)
        # This should catch horizontal/lying falls (including your sample video)
        # and ignore most bending cases.
        # -----------------------------
        if pose_fallen or rule_fallen:
            fall_detected_for_this_video = True

            if angle is not None:
                text = f"FALL (angle={angle:.1f})"
            else:
                text = "FALL"

            cv2.putText(
                annotated,
                text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )

            base_name, _ = os.path.splitext(filename)
            out_filename = f"{base_name}_frame{frame_idx:06d}.jpg"
            out_path = os.path.join(OUTPUT_FOLDER, out_filename)

            cv2.imwrite(out_path, annotated)

            print("🔥 FALL DETECTED (lying/horizontal) → saved to:", out_path)

            caption = (
                "🚨 FALL DETECTED (lying/horizontal)\n"
                f"Video: {filename}\n"
                f"Frame: {frame_idx}\n"
                f"Time: {time.ctime()}"
            )
            send_telegram_photo(out_path, caption=caption)

            # Only first fall per video; comment this out to get all falls
            break

    cap.release()

    if not fall_detected_for_this_video:
        print("OK → No horizontal lying person detected in this video")

cv2.destroyAllWindows()
print("\n✓ Processing complete.")
# =========================