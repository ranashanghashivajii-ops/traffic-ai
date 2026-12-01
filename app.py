import streamlit as st
import cv2
import time
import os
import numpy as np
import pandas as pd
from ultralytics import YOLO
from traffic_logic import decide_signal_phase

st.set_page_config(page_title="AI Smart Traffic Command Center - SIH1607", layout="wide")

st.title("🚦 AI Smart Traffic Command Center (SIH1607)")
st.caption("Adaptive Phase Optimization, Multi-Fleet Classification, and Emergency Corridor Preemption")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("🕹️ System Controls")
run_system = st.sidebar.toggle("Start Camera & AI Engine", True)

source_type = st.sidebar.radio("Select Video Input Source:", ["Live Webcam", "Pre-recorded Video Clip"], index=1)

# Auto-detect filename in repository
default_video = "traffic.mp4.mp4" if os.path.exists("traffic.mp4.mp4") else "traffic.mp4"

if source_type == "Live Webcam":
    camera_index = st.sidebar.selectbox("Camera Device Index", [0, 1], index=0)
    video_source = camera_index
else:
    video_source = st.sidebar.text_input("Enter Video Filename / Path", value=default_video)
    st.sidebar.caption("Tip: Video file ko project folder me hi rakhein.")

speed_limit = st.sidebar.slider("Speed Limit (km/h)", 30, 80, 50)

# --- LOAD AI MODEL (CACHED & LIGHTWEIGHT) ---
@st.cache_resource
def load_models():
    model_file = 'yolov8n.pt' if os.path.exists('yolov8n.pt') else 'yolov8s.pt'
    return YOLO(model_file)

model = load_models()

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
    
    density_display = st.empty()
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

classification_cache = {}
last_decision_time = 0

def identify_variant(crop, base_type, track_id):
    if track_id in classification_cache:
        return classification_cache[track_id]
    h, w, _ = crop.shape
    if h < 35 or w < 35:
        return base_type

    roof = crop[0:int(h * 0.35), :]
    hsv_roof = cv2.cvtColor(roof, cv2.COLOR_BGR2HSV)
    rp = roof.shape[0] * roof.shape[1] + 1e-5

    red_m = cv2.inRange(hsv_roof, np.array([0, 120, 130]), np.array([10, 255, 255])) + \
            cv2.inRange(hsv_roof, np.array([170, 120, 130]), np.array([180, 255, 255]))
    if (cv2.countNonZero(red_m) / rp) > 0.05:
        classification_cache[track_id] = 'ambulance'
        return 'ambulance'

    blue_m = cv2.inRange(hsv_roof, np.array([100, 140, 110]), np.array([135, 255, 255]))
    if (cv2.countNonZero(blue_m) / rp) > 0.05:
        classification_cache[track_id] = 'police'
        return 'police'

    classification_cache[track_id] = base_type
    return base_type

# --- MAIN STREAM ENGINE ---
if run_system:
    actual_path = video_source
    if not os.path.exists(str(actual_path)):
        if os.path.exists("traffic.mp4.mp4"):
            actual_path = "traffic.mp4.mp4"
        elif os.path.exists("traffic.mp4"):
            actual_path = "traffic.mp4"
            
    cap = cv2.VideoCapture(actual_path)

    if not cap.isOpened():
        st.error(f"Error: Video source '{video_source}' open nahi ho saka.")

    frame_count = 0

    while cap.isOpened() and run_system:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        # Har dusra frame skip taaki CPU choke na ho
        frame_count += 1
        if frame_count % 2 != 0:
            continue

        # Cloud CPU optimized resolution
        frame = cv2.resize(frame, (480, 270))
        h, w, _ = frame.shape
        curr_time = time.time()

        # Fast inference
        results = model.track(source=frame, persist=True, conf=0.35, imgsz=256, classes=TARGET_CLASSES, verbose=False)

        cv2.line(frame, (0, int(h * 0.45)), (w, int(h * 0.45)), (255, 120, 0), 2)
        cv2.line(frame, (0, int(h * 0.75)), (w, int(h * 0.75)), (0, 0, 255), 2)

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

                cfg = VARIANT_CONFIG.get(v_type, VARIANT_CONFIG['car'])
                col = cfg['color']

                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                badge = f"#{trk_id} {cfg['display']}"
                cv2.putText(frame, badge, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)

        # Traffic controller logic calculation
        if curr_time - last_decision_time > 1.0:
            traffic_state = {
                'NORTH': {'vehicles': live_counts, 'emergency': emergency_detected},
                'SOUTH': {'vehicles': {'car': 3, 'motorcycle': 4, 'bus': 1, 'truck': 0}, 'emergency': False},
                'EAST':  {'vehicles': {'car': 2, 'motorcycle': 2, 'bus': 0, 'truck': 0}, 'emergency': False},
                'WEST':  {'vehicles': {'car': 1, 'motorcycle': 1, 'bus': 0, 'truck': 0}, 'emergency': False}
            }
            decision = decide_signal_phase(traffic_state)
            last_decision_time = curr_time

            if decision["mode"] == "EMERGENCY_OVERRIDE":
                status_alert.error(f"🚨 **EMERGENCY CORRIDOR:** {priority_tag.upper()} Priority Override!")
            else:
                status_alert.success(f"🟢 **ADAPTIVE FLOW:** {decision['reason']}")

            metric_phase.metric("Target Green Phase", decision["target_phase"])
            metric_timer.metric("Allocated Green Time", f"{decision['green_time']}s")

            pcu_summary = " | ".join([f"**{k}:** {v} PCU" for k, v in decision['pcu_scores'].items()])
            density_display.markdown(f"📊 **Density Scores:** {pcu_summary}")
            savings_placeholder.info(f"🌱 Fuel Saved: **{decision['fuel_saved_liters']} L** | CO₂ Avoided: **{decision['co2_saved_kg']} kg**")

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Warning-free clean frame rendering
        cam_placeholder.image(frame_rgb, channels="RGB")
        
        # Smooth streaming delay
        time.sleep(0.06)

    cap.release()
