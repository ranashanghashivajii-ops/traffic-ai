import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO('yolov8s.pt')
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

# Classes: car, bus, truck
VEHICLE_IDS = [2, 5, 7]

def check_emergency_beacon(vehicle_crop):
    """
    Vehicle ke top 30% hisse (roof) me Red Emergency light search karta hai
    """
    h, w, _ = vehicle_crop.shape
    if h < 40 or w < 40:
        return False
        
    # Sirf roof (chhat) ka hissa dekho
    roof = vehicle_crop[0:int(h * 0.35), :]
    
    # BGR to HSV color space me convert karein
    hsv = cv2.cvtColor(roof, cv2.COLOR_BGR2HSV)
    
    # Red color range (Emergency beacon)
    lower_red1 = np.array([0, 120, 150])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 150])
    upper_red2 = np.array([180, 255, 255])
    
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = mask1 + mask2
    
    # Agar roof par red light pixels significant hain
    red_pixel_count = cv2.countNonZero(red_mask)
    total_roof_pixels = roof.shape[0] * roof.shape[1]
    
    ratio = red_pixel_count / (total_roof_pixels + 1e-5)
    return ratio > 0.05  # 5% se zyada red beacon light

print("Auto-Emergency Detection Active! Camera ke samne red flasher / ambulance pic dikhayein.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
        
    frame = cv2.resize(frame, (960, 540))
    results = model.predict(frame, conf=0.35, classes=VEHICLE_IDS, verbose=False)
    
    ambulance_found = False
    
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]
            
            is_emergency = check_emergency_beacon(crop)
            
            if is_emergency:
                ambulance_found = True
                # Red border for Ambulance
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(frame, "AMBULANCE DETECTED!", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            else:
                # Normal vehicle
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, "Vehicle", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Screen Warning Banner
    if ambulance_found:
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 255), -1)
        cv2.putText(frame, "CRITICAL: EMERGENCY CORRIDOR AUTO-TRIGGERED!", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
                    
    cv2.imshow("Auto Emergency Vision - SIH1607", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()