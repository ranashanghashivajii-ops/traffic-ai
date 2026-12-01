import cv2
from ultralytics import YOLO

# Pre-trained lightweight AI model load karein
model = YOLO('yolov8n.pt')

# Webcam start karein (0 = Default laptop/PC camera)
cap = cv2.VideoCapture(0)

# Target vehicle classes (COCO dataset IDs: car=2, motorcycle=3, bus=5, truck=7)
VEHICLE_CLASSES = [2, 3, 5, 7]

print("Camera chalu ho raha hai... Band karne ke liye keyboard par 'q' dabayein.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Camera feed nahi mil rahi.")
        break

    # AI Model se frame me objects detect karein
    results = model(frame, verbose=False)
    
    vehicle_count = 0

    # Har detected object ko check karein
    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            # Agar object Car, Bike, Bus ya Truck hai aur confidence 50% se zyada hai
            if cls_id in VEHICLE_CLASSES and conf > 0.5:
                vehicle_count += 1
                
                # Gaadi ke charo taraf box draw karein
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                label = f"{model.names[cls_id]} {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Screen par live count likhein
    cv2.putText(frame, f"Total Vehicles Detected: {vehicle_count}", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Frame display karein
    cv2.imshow("AI Live Traffic Vision - SIH1607", frame)

    # Keyboard par 'q' dabane par window band ho jayegi
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
