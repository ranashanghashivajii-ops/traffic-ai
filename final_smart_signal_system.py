import cv2
import time
import numpy as np
from ultralytics import YOLO
import easyocr
from traffic_logic import decide_signal_phase, calculate_lane_pcu

print("Initializing Complete Smart Traffic System (Vision + Controller)...")
model = YOLO('yolov8s.pt')
ocr_reader = easyocr.Reader(['en'], gpu=False)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

TARGET_CLASSES = [1, 2, 3, 5, 7]

VARIANT_CONFIG = {
    'ambulance':    {'color': (0, 0, 255),     'display': 'AMBULANCE (EMERGENCY)'},
    'police':       {'color': (255, 140, 0),   'display': 'POLICE / PCR'},
    'fire_brigade': {'color': (0, 69, 255),    'display': 'FIRE BRIGADE'},
    'car':          {'color': (0, 255, 0),     'display': 'CAR / SEDAN / SUV'},
    'motorcycle':   {'color': (0, 255, 255),   'display': 'MOTORCYCLE / BIKE'},
    'bus':          {'color': (255, 0, 255),   'display': 'BUS / PASSENGER'},
    'truck':        {'color': (0, 165, 255),   'display': 'TRUCK / COMMERCIAL'},
    'bicycle':      {'color': (200, 200, 200), 'display': 'BICYCLE / CYCLIST'}
}

# Speed lines
LINE_1_Y = 160
LINE_2_Y = 360
REAL_DISTANCE_METERS = 8.0
SPEED_LIMIT_KMH = 50.0

vehicle_tracker = {}
classification_cache = {}

# Signal Controller State
last_decision_time = time.time()
signal_phase = "NORTH_SOUTH"
green_timer = 20
reason_text = "System Initializing..."
emergency_mode_active = False

def identify_vehicle_variant(crop, base_type, track_id):
    if track_id in classification_cache:
        return classification_cache[track_id]

    h, w, _ = crop.shape
    if h < 40 or w < 40:
        return base_type

    # Fire Brigade Check
    if base_type in ['truck', 'bus']:
        hsv_full = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        r1 = cv2.inRange(hsv_full, np.array([0, 100, 100]), np.array([10, 255, 255]))
        r2 = cv2.inRange(hsv_full, np.array([170, 100, 100]), np.array([180, 255, 255]))
        if (cv2.countNonZero(r1 + r2) / (h * w + 1e-5)) > 0.18:
            classification_cache[track_id] = 'fire_brigade'
            return 'fire_brigade'

    # Roof Beacon Check
    roof = crop[0:int(h * 0.35), :]
    hsv_roof = cv2.cvtColor(roof, cv2.COLOR_BGR2HSV)
    roof_pixels = roof.shape[0] * roof.shape[1] + 1e-5

    red_m1 = cv2.inRange(hsv_roof, np.array([0, 120, 130]), np.array([10, 255, 255]))
    red_m2 = cv2.inRange(hsv_roof, np.array([170, 120, 130]), np.array([180, 255, 255]))
    has_red = (cv2.countNonZero(red_m1 + red_m2) / roof_pixels) > 0.04

    blue_m = cv2.inRange(hsv_roof, np.array([100, 140, 110]), np.array([135, 255, 255]))
    has_blue = (cv2.countNonZero(blue_m) / roof_pixels) > 0.04

    if has_red or has_blue:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        ocr_texts = ocr_reader.readtext(gray, detail=0)
        text = " ".join(ocr_texts).lower().replace(" ", "")

        if has_red and any(k in text for k in ['ambulance', 'ecnalubma', 'ambul', 'ambu']):
            classification_cache[track_id] = 'ambulance'
            return 'ambulance'

        if has_blue and any(k in text for k in ['police', 'pcr', '112', 'patrol']):
            classification_cache[track_id] = 'police'
            return 'police'

    classification_cache[track_id] = base_type
    return base_type

print("\n--- Integrated Smart Traffic System Running ---")
print("Press 'q' to Quit\n")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1020, 580))
    h, w, _ = frame.shape
    current_time = time.time()

    results = model.track(source=frame, persist=True, conf=0.32, iou=0.45, classes=TARGET_CLASSES, verbose=False)

    # Reference speed lines
    cv2.line(frame, (0, LINE_1_Y), (w - 200, LINE_1_Y), (255, 120, 0), 2)
    cv2.line(frame, (0, LINE_2_Y), (w - 200, LINE_2_Y), (0, 0, 255), 2)

    live_counts = {'car': 0, 'motorcycle': 0, 'bus': 0, 'truck': 0}
    emergency_present = False
    priority_label = None

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        classes = results[0].boxes.cls.cpu().numpy().astype(int)

        for box, track_id, cls_id in zip(boxes, ids, classes):
            x1, y1, x2, y2 = box
            base_type = model.names[cls_id]
            crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]

            v_type = identify_vehicle_variant(crop, base_type, track_id) if crop.size > 0 else base_type

            # Density category count
            if v_type in live_counts:
                live_counts[v_type] += 1
            elif v_type in ['ambulance', 'police', 'fire_brigade']:
                live_counts['car'] += 1

            if v_type in ['ambulance', 'fire_brigade']:
                emergency_present = True
                priority_label = v_type
            elif v_type == 'police' and not emergency_present:
                priority_label = 'police'

            cfg = VARIANT_CONFIG.get(v_type, VARIANT_CONFIG['car'])
            box_color = cfg['color']

            # Speed tracking
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            if track_id not in vehicle_tracker:
                vehicle_tracker[track_id] = {'start_time': None, 'speed': None}

            if LINE_1_Y - 15 <= cy <= LINE_1_Y + 15 and vehicle_tracker[track_id]['start_time'] is None:
                vehicle_tracker[track_id]['start_time'] = current_time
            elif LINE_2_Y - 15 <= cy <= LINE_2_Y + 15:
                if vehicle_tracker[track_id]['start_time'] is not None and vehicle_tracker[track_id]['speed'] is None:
                    dt = current_time - vehicle_tracker[track_id]['start_time']
                    if dt > 0.08:
                        vehicle_tracker[track_id]['speed'] = round((REAL_DISTANCE_METERS / dt) * 3.6, 1)

            spd = vehicle_tracker[track_id]['speed']
            spd_text = f"{spd} km/h" if spd else "Measuring..."
            if spd and spd > SPEED_LIMIT_KMH:
                spd_text += " [OVERSPEED!]"
                box_color = (0, 0, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            badge = f"#{track_id} {cfg['display']} | {spd_text}"
            bw = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]
            cv2.rectangle(frame, (x1, max(0, y1 - 22)), (x1 + bw + 10, max(22, y1)), box_color, -1)
            cv2.putText(frame, badge, (x1 + 5, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)

    # --- TRAFFIC SIGNAL LOGIC UPDATE (Every 1 second) ---
    if current_time - last_decision_time > 1.0:
        traffic_state = {
            'NORTH': {'vehicles': live_counts, 'emergency': emergency_present},
            'SOUTH': {'vehicles': {'car': 4, 'motorcycle': 6, 'bus': 1, 'truck': 0}, 'emergency': False},
            'EAST':  {'vehicles': {'car': 2, 'motorcycle': 3, 'bus': 0, 'truck': 0}, 'emergency': False},
            'WEST':  {'vehicles': {'car': 1, 'motorcycle': 2, 'bus': 0, 'truck': 0}, 'emergency': False}
        }
        decision = decide_signal_phase(traffic_state)
        signal_phase = decision["target_phase"]
        green_timer = decision["green_time"]
        reason_text = decision["reason"]
        emergency_mode_active = (decision["mode"] == "EMERGENCY_OVERRIDE")
        last_decision_time = current_time

    # --- TOP STATUS BAR ---
    cv2.rectangle(frame, (0, 0), (w, 45), (20, 20, 20), -1)
    if emergency_mode_active:
        cv2.putText(frame, f"🚨 EMERGENCY PREEMPTION: {priority_label.upper()} VERIFIED - GREEN CORRIDOR ACTIVE",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 255), 2)
    else:
        current_pcu = calculate_lane_pcu(live_counts)
        cv2.putText(frame, f"AI TRAFFIC CONTROLLER | Live North PCU: {current_pcu} | {reason_text[:65]}",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 2)

    # --- RIGHT PANEL: TRAFFIC LIGHT HUD ---
    p_x1, p_y1 = w - 190, 60
    p_x2, p_y2 = w - 15, 300
    cv2.rectangle(frame, (p_x1, p_y1), (p_x2, p_y2), (25, 25, 25), -1)
    cv2.rectangle(frame, (p_x1, p_y1), (p_x2, p_y2), (200, 200, 200), 1)

    cv2.putText(frame, "TRAFFIC SIGNAL", (p_x1 + 18, p_y1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # North Signal Check
    is_north_green = (signal_phase == "NORTH_SOUTH")
    red_lamp = (40, 40, 40) if is_north_green else (0, 0, 255)
    green_lamp = (0, 255, 0) if is_north_green else (40, 40, 40)

    # Light bulbs
    cv2.circle(frame, (p_x1 + 87, p_y1 + 65), 22, red_lamp, -1)
    cv2.circle(frame, (p_x1 + 87, p_y1 + 125), 22, green_lamp, -1)

    # Labels
    status_label = "NORTH: GREEN" if is_north_green else "NORTH: RED"
    cv2.putText(frame, status_label, (p_x1 + 15, p_y1 + 175), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"Timer: {green_timer}s", (p_x1 + 25, p_y1 + 205), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

    cv2.imshow("Master Traffic AI & Signal Controller - SIH1607", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()