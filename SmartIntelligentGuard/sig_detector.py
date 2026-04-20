import cv2
from ultralytics import YOLO
import time
import datetime
import os

print("Smart Intelligent Guard starting...")
model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture(0)

person_timer = {}
ALERT_TIME = 10
alert_count = 0
last_alert_saved = 0  # Prevent saving duplicate alerts too frequently

# Create log folders
os.makedirs("logs", exist_ok=True)
os.makedirs("screenshots", exist_ok=True) 
log_file = f"logs/alerts_{datetime.date.today()}.txt"

def save_alert(alert_type, confidence, frame):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{now} | {alert_type} | Confidence: {confidence:.0%}\n"
    
    # Save text log
    with open(log_file, "a") as f:
        f.write(line)
    
    # Save screenshot
    screenshot_name = f"screenshots/alert_{datetime.datetime.now().strftime('%H-%M-%S')}.jpg"
    cv2.imwrite(screenshot_name, frame)
    
    print(f"Alert saved: {line.strip()}")
    print(f"Screenshot: {screenshot_name}")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)
    current_time = time.time()
    person_found = False

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]

            if label == 'person' and conf > 0.50:
                person_found = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                if 'person_1' not in person_timer:
                    person_timer['person_1'] = current_time

                time_in_frame = current_time - person_timer['person_1']

                if time_in_frame < 5:
                    color = (0, 255, 0)
                    status = "Normal"
                elif time_in_frame < ALERT_TIME:
                    color = (0, 165, 255)
                    status = "Watching..."
                else:
                    color = (0, 0, 255)
                    status = "ALERT! Loitering!"

                    # Save at most once every 5 seconds
                    if current_time - last_alert_saved > 5:
                        save_alert("Loitering Detected", conf, frame)
                        last_alert_saved = current_time
                        alert_count += 1

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                text = f"{status} | {time_in_frame:.0f}s | {conf:.0%}"
                cv2.putText(frame, text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, color, 2)

    if not person_found:
        person_timer = {}

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 45), (0, 0, 0), -1)
    cv2.putText(frame,
                f"Smart Intelligent Guard  |  Alerts: {alert_count}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)

    cv2.imshow("SIG - Smart Intelligent Guard", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"\nSession complete!")
print(f"Total alerts: {alert_count}")
print(f"Log file: {log_file}")