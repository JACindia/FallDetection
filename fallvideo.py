#!/usr/bin/env python3
# =========================
# FALL DETECTION ON IMAGE FOLDER (POSE + RULE)
# - Keeps all fall logic unchanged
# - Shows fallen images in a window
# - Annotates output image with boxes / labels
# - Sends fallen image to Telegram with filename in caption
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
pose_model = YOLO("yolo models/yolov8n-pose.pt")  # pose weights (unchanged logic)
detect_model = YOLO("yolov8m.pt")                 # detect weights

device = "cuda" if torch.cuda.is_available() else "cpu"
pose_model.to(device)
detect_model.to(device)
print("Using device:", device)

# =========================
# CUSTOMIZATION - set folders
# =========================
INPUT_FOLDER = r"C:\Users\User\Downloads\setElderly\SetElderly"        # <-- change to your input folder
OUTPUT_FOLDER = "fallen_output"      # <-- change to desired output folder

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =========================
# HELPERS (unchanged detection logic)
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
    except:
        return None

# =========================
# RULE-BASED BBOX CHECK (thresholds unchanged)
# =========================
WIDTH_T = 127
HEIGHT_T = 236
Y1_T = 115
FLOOR_ZONE_RATIO = 0.85  # bottom 15%

def is_fallen_box(x1, y1, x2, y2, frame_h):
    width = x2 - x1
    height = y2 - y1
    floor_min = int(frame_h * FLOOR_ZONE_RATIO)
    on_floor = y2 >= floor_min
    wide_short = (width > WIDTH_T) and (height < HEIGHT_T) and (y1 > Y1_T)
    return on_floor and wide_short

# =========================
# PROCESS IMAGES
# =========================
print("📁 Processing images from:", INPUT_FOLDER)

for filename in sorted(os.listdir(INPUT_FOLDER)):
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img_path = os.path.join(INPUT_FOLDER, filename)
    frame = cv2.imread(img_path)

    if frame is None:
        print("✗ Could not read:", img_path)
        continue

    print("\n=======================================")
    print("Processing:", filename)

    # Make a copy for annotations
    annotated = frame.copy()

    # -----------------------------
    # POSE MODEL (unchanged)
    # -----------------------------
    pose_results = pose_model(frame, conf=0.3, verbose=False)[0]
    y_values = extract_y_values(pose_results)
    angle = torso_angle(pose_results)

    pose_fallen = False
    if angle is not None and angle <= 35:
        pose_fallen = True
        print("POSE → Fallen posture detected (Angle:", angle, ")")
        # annotate that pose indicates fallen
        cv2.putText(annotated, f"POSE_FALL (angle={angle:.1f})", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    # -----------------------------
    # RULE-BASED MODEL (unchanged)
    # -----------------------------
    rule_fallen = False
    detect_results = detect_model(frame, conf=0.3, classes=[0], verbose=False)[0]

    h, w = frame.shape[:2]
    boxes_to_draw = []

    if detect_results.boxes is not None:
        boxes = detect_results.boxes.xyxy.cpu().numpy()
        for (x1f, y1f, x2f, y2f) in boxes:
            x1, y1, x2, y2 = int(x1f), int(y1f), int(x2f), int(y2f)
            if is_fallen_box(x1, y1, x2, y2, h):
                rule_fallen = True
                print(f"RULE → Fallen bounding-box detected: {x1,y1,x2,y2}")
                boxes_to_draw.append((x1, y1, x2, y2, "FALLEN"))
            else:
                boxes_to_draw.append((x1, y1, x2, y2, "OK"))

    # Draw bounding boxes & labels on annotated image
    for (x1, y1, x2, y2, label) in boxes_to_draw:
        if label == "FALLEN":
            color = (0, 0, 255)  # red for fallen
        else:
            color = (0, 255, 0)  # green for OK
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, label, (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # -----------------------------
    # FINAL DECISION (unchanged)
    # -----------------------------
    if pose_fallen or rule_fallen:
        out_path = os.path.join(OUTPUT_FOLDER, filename)
        cv2.imwrite(out_path, annotated)  # save annotated image

        print("🔥 FALL DETECTED → saved to:", out_path)

        # Show the fallen annotated image to user
        window_title = f"FALLEN - {filename}"
        cv2.imshow(window_title, annotated)
        # display for a short time until a key is pressed - non-blocking wait
        # press any key in the window to close it and continue to next image
        print("Press any key in the image window to continue...")
        cv2.waitKey(0)
        cv2.destroyWindow(window_title)

        # Send the image to Telegram, include filename in caption
        caption = f"🚨 FALL DETECTED\nFile: {filename}\nTime: {time.ctime()}"
        send_telegram_photo(out_path, caption=caption)
    else:
        print("OK → No fallen person in this image")

# Cleanup windows if any left
cv2.destroyAllWindows()
print("\n✓ Processing complete.")
