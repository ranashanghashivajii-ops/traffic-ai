import streamlit as st
import cv2
import time
import os
import numpy as np
import pandas as pd
import plotly.express as px
from ultralytics import YOLO
from traffic_logic import decide_signal_phase, calculate_lane_pcu

# Safe EasyOCR Import
try:
    import easyocr
    HAS_EASYOCR = True
except ImportError:
    HAS_EASYOCR = False

st.set_page_config(page_title="AI Smart Traffic Command Center - SIH1607", layout="wide")

st.title("🚦 AI Smart Traffic Command Center (SIH1607)")
st.caption("Adaptive Phase Optimization, Multi-Fleet Classification, and Emergency Corridor Preemption")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("🕹️ System Controls")
run_system = st.sidebar.toggle("Start Camera & AI Engine", True)

source_type = st.sidebar.radio("Select Video Input Source:", ["Live Webcam", "Pre-recorded Video Clip"])

if source_type == "Live Webcam":
    camera_index = st.sidebar.selectbox("Camera Device Index", [0, 1], index=0)
    video_source = camera_index
else:
    # Auto-detection check for filename
    initial_val = "traffic.mp4.mp4" if os.path.exists("traffic.mp4.mp4") else "traffic.mp4"
    video_source = st.sidebar.text_input("Enter Video Filename / Path", value=initial_val)
    st.sidebar.caption("Tip: Video file ko project folder me hi rakhein.")

speed_limit = st.sidebar.slider("Speed Limit (km/h)", 30, 80, 50)

# --- LOAD AI MODELS (CACHED) ---
@st.cache_resource
def load_models():
    # Cloud CPU ke liye yolov8n (nano) bohot fast aur light hota hai
    model_name = 'yolov8n.pt' if os.path.exists('yolov8n.pt') else 'yolov8s.pt'
    model = YOLO(model_name)
    ocr = easyocr.Reader(['en'], gpu=False) if HAS_EASYOCR else None
    return model, ocr

model, ocr_reader = load_models()

# --- DASHBOARD LAYOUT ---
col_cam, col_ctrl = st.columns([1.6, 1])

with col_cam:
    st.subheader("📹 Live Intersection CCTV Feed")
    cam_placeholder = st.empty()

with col_ctrl:
    st.subheader("🚥 Signal Controller & Analytics")
    status_alert = st.empty()
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        metric_phase = st.empty()
    with col_m2:
        metric_timer = st.empty()
    
    chart_placeholder = st.empty()
    savings_placeholder = st.empty()

TARGET_CLASSES = [1, 2, 3, 5, 7]
VARIANT_CONFIG = {
    'ambulance':    {'color': (0, 0, 255),   'display': 'AMBULANCE (EMERGENCY)'},
    'police':       {'color': (255, 140, 0), 'display': 'POLICE / PCR'},
    'fire_brigade': {'color': (0, 69, 255),  'display': 'FIRE BRIGADE'},
    'car':          {'color': (0, 255, 0),   'display': 'CAR'},
    'motorcycle':   {'color': (0, 255, 255), 'display': 'MOTORCYCLE'},
    'bus':          {'color': (255, 0, 255), 'display': 'BUS'},
    'truck':        {'color': (0, 165, 255), 'display': 'TRUCK'},
    'bicycle':      {'color': (200, 200, 200),'display': 'BICYCLE'}
}

LINE_1_Y = 140
LINE_2_Y = 320
REAL_DISTANCE_METERS = 8.0

vehicle_tracker = {}
classification_cache = {}
last_decision_time = 0

def identify_variant(crop, base_type, track_id):
    if track_id in classification_cache:
        return classification_cache[track_id]
    h, w, _ = crop.shape
    if h < 40 or w < 40:
        return base_type

    # 1. Fire Brigade Check
    if base_type in ['truck', 'bus']:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        r1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
        r2 = cv2.inRange(hsv, np.array([170, 100, 100]), np.array([180, 255, 255]))
        if (cv2.countNonZero(r1 + r2) / (h * w + 1e-5)) > 0.18:
            classification_cache[track_id] = 'fire_brigade'
            return 'fire_brigade'

    # 2. Roof Beacon Check
    roof = crop[0:int(h * 0.35), :]
    hsv_roof = cv2.cvtColor(roof, cv2.COLOR_BGR2HSV)
    rp = roof.shape[0] * roof.shape[1] + 1e-5

    red_m = cv2.inRange(hsv_roof, np.array([0, 120, 130]), np.array([10, 255, 255])) + \
            cv2.inRange(hsv_roof, np.array([170, 120, 130]), np.array([180, 255, 255]))
    has_red = (cv2.countNonZero(red_m) / rp) > 0.04

    blue_m = cv2.inRange(hsv_roof, np.array([100, 140, 110]), np.array([135, 255, 255]))
    has_blue = (cv2.countNonZero(blue_m) / rp) > 0.04

    # 3. Text Check
    if has_red:
        if ocr_reader is not None:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            txt = " ".join(ocr_reader.readtext(gray, detail=0)).lower().replace(" ", "")
            if any(k in txt for k in ['ambulance', 'ecnalubma', 'ambul', 'ambu']):
                classification_cache[track_id] = 'ambulance'
                return 'ambulance'
        else:
            classification_cache[track_id] = 'ambulance'
            return 'ambulance'

    if has_blue:
        if ocr_reader is not None:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            txt = " ".join(ocr_reader.readtext(gray, detail=0)).lower().replace(" ", "")
            if any(k in txt for k in ['police', 'pcr', '112']):
                classification_cache[track_id] = 'police'
                return 'police'
        else:
            classification_cache[track_id] = 'police'
            return 'police'

    classification_cache[track_id] = base_type
    return base_type

# --- MAIN STREAM ENGINE ---
if run_system:
    if source_type == "Live Webcam":
        cap = cv2.VideoCapture(video_source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(video_source)
    else:
        # File path fallback
        actual_path = video_source
        if not os.path.exists(actual_path):
            if os.path.exists("traffic.mp4.mp4"):
                actual_path = "traffic.mp4.mp4"
            elif os.path.exists("traffic.mp4"):
                actual_path = "traffic.mp4"
        cap = cv2.VideoCapture(actual_path)

    if not cap.isOpened():
        st.error(f"Error: Video source '{video_source}' open nahi ho saka.")

    # CPU load counter
    frame_count = 0

    while cap.isOpened() and run_system:
        ret, frame = cap.read()
        if not ret:
            if source_type != "Live Webcam":
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            else:
                st.warning("Webcam connection break ho gaya.")
                break

        # Har 3 me se 2 frame skip (CPU freeze aur throttle se bachega)
        frame_count += 1
        if frame_count % 3 != 0:
            continue

        # Cloud CPU optimization: 640x360 resolution
        frame = cv2.resize(frame, (640, 360))
        h, w, _ = frame.shape
        curr_time = time.time()

        # Fast tracking inference (imgsz=320)
        results = model.track(source=frame, persist=True, conf=0.32, iou=0.45, imgsz=320, classes=TARGET_CLASSES, verbose=False)

        cv2.line(frame, (0, LINE_1_Y), (w, LINE_1_Y), (255, 120, 0), 2)
        cv2.line(frame, (0, LINE_2_Y), (w, LINE_2_Y), (0, 0, 255), 2)

        live_counts = {'car': 0, 'motorcycle': 0, 'bus': 0, 'truck': 0}
        emergency_detected = False
        priority_tag = None

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            classes = results[0].boxes.cls.cpu().numpy().astype(int)

            for box, trk_id, cls_id in zip(boxes, ids, classes):
                x1, y1, x2, y2 = box
                base = model.names[cls_id]
                crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]

                v_type = identify_variant(crop, base, trk_id) if crop.size > 0 else base

                if v_type in live_counts:
                    live_counts[v_type] += 1
                elif v_type in ['ambulance', 'police', 'fire_brigade']:
                    live_counts['car'] += 1

                if v_type in ['ambulance', 'fire_brigade']:
                    emergency_detected = True
                    priority_tag = v_type
                elif v_type == 'police' and not emergency_detected:
                    priority_tag = 'police'

                cfg = VARIANT_CONFIG.get(v_type, VARIANT_CONFIG['car'])
                col = cfg['color']

                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                if trk_id not in vehicle_tracker:
                    vehicle_tracker[trk_id] = {'start_time': None, 'speed': None}

                if LINE_1_Y - 15 <= cy <= LINE_1_Y + 15 and vehicle_tracker[trk_id]['start_time'] is None:
                    vehicle_tracker[trk_id]['start_time'] = curr_time
                elif LINE_2_Y - 15 <= cy <= LINE_2_Y + 15:
                    if vehicle_tracker[trk_id]['start_time'] is not None and vehicle_tracker[trk_id]['speed'] is None:
                        dt = curr_time - vehicle_tracker[trk_id]['start_time']
                        if dt > 0.08:
                            vehicle_tracker[trk_id]['speed'] = round((REAL_DISTANCE_METERS / dt) * 3.6, 1)

                spd = vehicle_tracker[trk_id]['speed']
                spd_lbl = f"{spd} km/h" if spd else "Measuring..."
                if spd and spd > speed_limit:
                    spd_lbl += " [OVERSPEED]"
                    col = (0, 0, 255)

                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                badge = f"#{trk_id} {cfg['display']} | {spd_lbl}"
                cv2.putText(frame, badge, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1)

        if curr_time - last_decision_time > 1.0:
            traffic_state = {
                'NORTH': {'vehicles': live_counts, 'emergency': emergency_detected},
                'SOUTH': {'vehicles': {'car': 4, 'motorcycle': 6, 'bus': 1, 'truck': 0}, 'emergency': False},
                'EAST':  {'vehicles': {'car': 2, 'motorcycle': 3, 'bus': 0, 'truck': 0}, 'emergency': False},
                'WEST':  {'vehicles': {'car': 1, 'motorcycle': 2, 'bus': 0, 'truck': 0}, 'emergency': False}
            }
            decision = decide_signal_phase(traffic_state)
            last_decision_time = curr_time

            if decision["mode"] == "EMERGENCY_OVERRIDE":
                status_alert.error(f"🚨 **EMERGENCY CORRIDOR ACTIVE:** {priority_tag.upper()} Verified! Signal Overridden.")
            else:
                status_alert.success(f"🟢 **ADAPTIVE FLOW:** {decision['reason']}")

            metric_phase.metric("Target Green Phase", decision["target_phase"])
            metric_timer.metric("Allocated Green Time", f"{decision['green_time']}s")

            df_pcu = pd.DataFrame({
                "Approach": list(decision["pcu_scores"].keys()),
                "PCU Density": list(decision["pcu_scores"].values())
            })
            fig = px.bar(df_pcu, x="Approach", y="PCU Density", color="Approach", height=230)
            fig.update_layout(margin=dict(l=10, r=10, t=25, b=10))
            chart_placeholder.plotly_chart(fig, use_container_width=True, key=f"pcu_chart_{last_decision_time}")

            savings_placeholder.info(f"🌱 Fuel Saved: **{decision['fuel_saved_liters']} L** | CO₂ Avoided: **{decision['co2_saved_kg']} kg**")

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cam_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

        # CPU ko relax karne ke liye 30ms sleep
        time.sleep(0.03)

    cap.release()
