import cv2
import time
import numpy as np
from ultralytics import YOLO
import easyocr

print("AI Detection Models load ho rahe hain... Thoda intezar karein.")
model = YOLO('yolov8s.pt')
ocr_reader = easyocr.Reader(['en'], gpu=False)

# Webcam start (Windows DirectShow fallback)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

# Target Classes: Bicycle=1, Car=2, Motorcycle=3, Bus=5, Truck=7
TARGET_CLASSES = [1, 2, 3, 5, 7]

# Har variant ke liye alag Color Scheme (BGR Format) aur Display Tag
VARIANT_CONFIG = {
    'ambulance':    {'color': (0, 0, 255),     'display': 'AMBULANCE (EMERGENCY)'},
    'police':       {'color': (255, 140, 0),   'display': 'POLICE / PCR'},
    'fire_brigade': {'color': (0, 69, 255),    'display': 'FIRE BRIGADE'},
    'car':          {'color': (0, 255, 0),     'display': 'CAR / SEDAN / SUV'},
    'motorcycle':   {'color': (0, 255, 255),   'display': 'MOTORCYCLE / BIKE'},
    'bus':          {'color': (255, 0, 255),   'display': 'BUS / HEAVY PASSENGER'},
    'truck':        {'color': (0, 165, 255),   'display': 'TRUCK / COMMERCIAL'},
    'bicycle':      {'color': (200, 200, 200), 'display': 'BICYCLE / CYCLIST'}
}

# Speed Measuring Virtual Lines (Y-coordinates)
LINE_1_Y = 160  # Entry Line (Blue)
LINE_2_Y = 360  # Exit Line (Red)
REAL_DISTANCE_METERS = 8.0  # Lines ke beech ka real-world distance
SPEED_LIMIT_KMH = 50.0

# Tracking & Verification Caches
vehicle_tracker = {}     # {track_id: {'start_time': t, 'speed': val}}
classification_cache = {} # {track_id: 'ambulance' / 'police' / etc.}

def identify_vehicle_variant(crop, base_type, track_id):
    """
    Har gaadi ka specific variant pehchanne ka engine
    """
    # Agar is gaadi ka identification pehle ho chuka hai, cache se uthao (FPS bachega)
    if track_id in classification_cache:
        return classification_cache[track_id]

    h, w, _ = crop.shape
    if h < 40 or w < 40:
        return base_type

    # 1. Fire Brigade Check: Badi gaadi + Body kaafi hadd tak Red ho
    if base_type in ['truck', 'bus']:
        hsv_full = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        r1 = cv2.inRange(hsv_full, np.array([0, 100, 100]), np.array([10, 255, 255]))
        r2 = cv2.inRange(hsv_full, np.array([170, 100, 100]), np.array([180, 255, 255]))
        red_body_ratio = cv2.countNonZero(r1 + r2) / (h * w + 1e-5)
        if red_body_ratio > 0.18:
            classification_cache[track_id] = 'fire_brigade'
            return 'fire_brigade'

    # 2. Roof Beacon Checks (Top 35% Roof Area)
    roof = crop[0:int(h * 0.35), :]
    hsv_roof = cv2.cvtColor(roof, cv2.COLOR_BGR2HSV)
    roof_pixels = roof.shape[0] * roof.shape[1] + 1e-5

    # Check Red Beacon Light (Ambulance candidate)
    red_mask1 = cv2.inRange(hsv_roof, np.array([0, 120, 130]), np.array([10, 255, 255]))
    red_mask2 = cv2.inRange(hsv_roof, np.array([170, 120, 130]), np.array([180, 255, 255]))
    has_red_beacon = (cv2.countNonZero(red_mask1 + red_mask2) / roof_pixels) > 0.04

    # Check Blue Beacon Light (Police candidate)
    blue_mask = cv2.inRange(hsv_roof, np.array([100, 140, 110]), np.array([135, 255, 255]))
    has_blue_beacon = (cv2.countNonZero(blue_mask) / roof_pixels) > 0.04

    # 3. Dual-Verification via OCR (Text Read karein)
    if has_red_beacon or has_blue_beacon:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        ocr_texts = ocr_reader.readtext(gray, detail=0)
        combined_text = " ".join(ocr_texts).lower().replace(" ", "")

        # Ambulance verify
        if has_red_beacon:
            ambulance_keys = ['ambulance', 'ecnalubma', 'ambul', 'ambu']
            if any(k in combined_text for k in ambulance_keys):
                classification_cache[track_id] = 'ambulance'
                return 'ambulance'

        # Police verify
        if has_blue_beacon:
            police_keys = ['police', 'pcr', '112', 'patrol']
            if any(k in combined_text for k in police_keys):
                classification_cache[track_id] = 'police'
                return 'police'

    # Agar koi emergency sign nahi mila, normal category save karein
    classification_cache[track_id] = base_type
    return base_type

print("\n--- Master Traffic AI Started Successfully ---")
print("Press 'q' in the window to Exit\n")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1020, 580))
    h, w, _ = frame.shape
    current_time = time.time()

    # Object Tracking with YOLOv8s
    results = model.track(
        source=frame,
        persist=True,
        conf=0.32,
        iou=0.45,
        classes=TARGET_CLASSES,
        verbose=False
    )

    # Reference Speed Lines Draw Karein
    cv2.line(frame, (0, LINE_1_Y), (w, LINE_1_Y), (255, 120, 0), 2)
    cv2.putText(frame, "ENTRY LINE 1", (15, LINE_1_Y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 120, 0), 1)

    cv2.line(frame, (0, LINE_2_Y), (w, LINE_2_Y), (0, 0, 255), 2)
    cv2.putText(frame, "EXIT LINE 2", (15, LINE_2_Y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

    active_priority_tag = None

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        classes = results[0].boxes.cls.cpu().numpy().astype(int)

        for box, track_id, cls_id in zip(boxes, ids, classes):
            x1, y1, x2, y2 = box
            base_type = model.names[cls_id]

            crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]

            # 1. Variant Classification
            v_type = base_type
            if crop.size > 0:
                v_type = identify_vehicle_variant(crop, base_type, track_id)

            if v_type in ['ambulance', 'fire_brigade', 'police']:
                active_priority_tag = v_type

            cfg = VARIANT_CONFIG.get(v_type, VARIANT_CONFIG['car'])
            box_color = cfg['color']
            display_title = cfg['display']

            # 2. Centroid & Speed Tracker
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            cv2.circle(frame, (cx, cy), 3, box_color, -1)

            if track_id not in vehicle_tracker:
                vehicle_tracker[track_id] = {'start_time': None, 'speed': None}

            # Check Entry Line Cross
            if LINE_1_Y - 15 <= cy <= LINE_1_Y + 15:
                if vehicle_tracker[track_id]['start_time'] is None:
                    vehicle_tracker[track_id]['start_time'] = current_time

            # Check Exit Line Cross
            elif LINE_2_Y - 15 <= cy <= LINE_2_Y + 15:
                if vehicle_tracker[track_id]['start_time'] is not None and vehicle_tracker[track_id]['speed'] is None:
                    dt = current_time - vehicle_tracker[track_id]['start_time']
                    if dt > 0.08:
                        calc_speed = (REAL_DISTANCE_METERS / dt) * 3.6
                        vehicle_tracker[track_id]['speed'] = round(calc_speed, 1)

            # Speed Display Format
            speed = vehicle_tracker[track_id]['speed']
            if speed is not None:
                if speed > SPEED_LIMIT_KMH:
                    speed_str = f"{speed} km/h [OVERSPEED!]"
                    box_color = (0, 0, 255)
                else:
                    speed_str = f"{speed} km/h"
            else:
                speed_str = "Measuring..."

            # 3. Draw Bounding Box & Top Badge
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            badge_text = f"#{track_id} {display_title} | {speed_str}"
            badge_w = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]

            # Background rectangle for text readability
            cv2.rectangle(frame, (x1, max(0, y1 - 24)), (x1 + badge_w + 12, max(24, y1)), box_color, -1)
            text_color = (0, 0, 0) if v_type in ['motorcycle', 'bicycle'] else (255, 255, 255)
            cv2.putText(frame, badge_text, (x1 + 6, max(16, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, text_color, 1, cv2.LINE_AA)

    # --- TOP STATUS BAR ---
    cv2.rectangle(frame, (0, 0), (w, 45), (20, 20, 20), -1)

    if active_priority_tag == 'ambulance':
        cv2.putText(frame, "🚨 CRITICAL: AMBULANCE VERIFIED (BEACON + TEXT) - GREEN CORRIDOR ACTIVE",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    elif active_priority_tag == 'fire_brigade':
        cv2.putText(frame, "🚒 EMERGENCY: FIRE BRIGADE INBOUND - IMMEDIATE CLEARANCE",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 69, 255), 2)
    elif active_priority_tag == 'police':
        cv2.putText(frame, "🚓 PRIORITY: POLICE / PCR VEHICLE VERIFIED - RAPID PASSAGE",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 160, 0), 2)
    else:
        cv2.putText(frame, "AI TRAFFIC RADAR | Multi-Variant Fleet & Speed Radar Active",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 2)

    cv2.imshow("Master Traffic AI - SIH1607", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()