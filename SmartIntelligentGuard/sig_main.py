import cv2
from ultralytics import YOLO
import time
import datetime
import os
import django
import math
import requests
from threading import Thread, Lock

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'sig_dashboard.settings')
django.setup()

from alerts.models import Alert

# ══════════════════════════════════════════════════
#  MULTI-CAMERA CONFIGURATION
# ══════════════════════════════════════════════════
# Add/remove cameras here. "source" can be:
#   - 0, 1, 2 ...  → USB/laptop cameras (0 = built-in, 1 = first USB, etc.)
#   - "http://192.168.1.X:8080/video"  → Phone IP Webcam app
#   - "rtsp://user:pass@IP:554/stream" → IP/CCTV camera
#   - "video.mp4"   → Video file for testing
CAMERAS = [
    {"id": "cam1", "name": "Cam 1 — Main Entrance",  "source": 0},
    {"id": "cam2", "name": "Cam 2 — Store Floor",    "source": "http://192.168.33.72:8080/video"},
]

# ── DETECTION THRESHOLDS ──
LOITER_TIME = 10
BAG_ALERT_TIME = 5
TRIAL_ROOM_TIME = 15
CROUCH_TIME = 4
RAPID_MOVE_THRESHOLD = 150
PERSON_CONF_THRESHOLD = 0.50
TRIAL_ZONE_X = 400
TRACK_MAX_AGE = 2.0
MAX_DIST = 100
LIVE_FRAME_WRITE_INTERVAL = 1.0

# Performance tuning
MODEL_IMGSZ = 480
DETECTION_INTERVAL = 2
MAX_DETECTIONS_PER_FRAME = 25
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
FPS_SMOOTHING = 0.9

# ── TELEGRAM NOTIFICATION SETTINGS ──
TELEGRAM_BOT_TOKEN = ""
TELEGRAM_CHAT_ID = ""

# ══════════════════════════════════════════════════
#  GLOBAL SETUP
# ══════════════════════════════════════════════════
print("Smart Intelligent Guard starting...")
print(f"Configured cameras: {len(CAMERAS)}")

# Shoplifting detection model (custom trained: 'normal' / 'shoplifting')
shoplift_model = YOLO('best_rebuilt.pt')
print(f"Shoplifting model loaded: {shoplift_model.names}")

# General object detection model (person, bags, bottles, etc.)
model = YOLO('yolov8n.pt')

target_classes = {'person', 'backpack', 'handbag', 'suitcase', 'bottle', 'cup', 'bowl'}
if isinstance(model.names, dict):
    class_name_pairs = model.names.items()
else:
    class_name_pairs = enumerate(model.names)
TARGET_CLASS_IDS = [cid for cid, name in class_name_pairs if name in target_classes]

# Shoplifting model class IDs
SHOPLIFT_CLASS_ID = [cid for cid, name in shoplift_model.names.items() if name == 'shoplifting']

os.makedirs("logs", exist_ok=True)
os.makedirs("screenshots", exist_ok=True)

log_file = f"logs/alerts_{datetime.date.today()}.txt"

# Thread-safe lock for database/file writes
db_lock = Lock()
total_alert_count = 0


# ══════════════════════════════════════════════════
#  ALERT & NOTIFICATION FUNCTIONS
# ══════════════════════════════════════════════════
def save_alert(alert_type, confidence, frame, camera_id, camera_name):
    global total_alert_count
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    screenshot_name = f"screenshots/{camera_id}_{alert_type.replace(' ','_')}_{datetime.datetime.now().strftime('%H-%M-%S')}.jpg"
    cv2.imwrite(screenshot_name, frame)
    
    with db_lock:
        Alert.objects.create(
            alert_type=alert_type,
            confidence=confidence * 100,
            screenshot=screenshot_name,
            camera_id=camera_id,
            camera_name=camera_name,
        )
        total_alert_count += 1
    
    line = f"{now} | [{camera_id}] {alert_type} | Confidence: {confidence:.0%}\n"
    with db_lock:
        with open(log_file, "a") as f:
            f.write(line)
    
    print(f"ALERT [{camera_id}]: {line.strip()}")
    print('\a', end='', flush=True)
    
    send_telegram_alert_async(alert_type, confidence, screenshot_name, camera_name)


def send_telegram_alert_async(alert_type, confidence, screenshot_path, camera_name):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    Thread(
        target=send_telegram_alert,
        args=(alert_type, confidence, screenshot_path, camera_name),
        daemon=True,
    ).start()


def send_telegram_alert(alert_type, confidence, screenshot_path, camera_name):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    caption = (
        f"🚨 *SIG ALERT* 🚨\n\n"
        f"*Camera:* {camera_name}\n"
        f"*Type:* {alert_type}\n"
        f"*Confidence:* {confidence:.0%}\n"
        f"*Time:* {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    
    try:
        with open(screenshot_path, 'rb') as photo:
            payload = {'chat_id': TELEGRAM_CHAT_ID, 'caption': caption, 'parse_mode': 'Markdown'}
            files = {'photo': photo}
            response = requests.post(url, data=payload, files=files, timeout=5)
            if response.status_code == 200:
                print(f"📱 ✅ Telegram sent for {camera_name}")
            else:
                print(f"❌ Telegram Error: {response.text}")
    except Exception as e:
        print(f"❌ Telegram Exception: {e}")


# ══════════════════════════════════════════════════
#  CAMERA WORKER (runs in its own thread per camera)
# ══════════════════════════════════════════════════
def camera_worker(cam_config):
    """
    Each camera gets its own independent detection loop with
    its own tracking state, alert cooldowns, and frame counter.
    """
    cam_id = cam_config["id"]
    cam_name = cam_config["name"]
    cam_source = cam_config["source"]
    
    print(f"[{cam_id}] Starting: {cam_name} (source: {cam_source})")
    
    cap = cv2.VideoCapture(cam_source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    if not cap.isOpened():
        print(f"[{cam_id}] ERROR: Cannot open camera source '{cam_source}'")
        return
    
    print(f"[{cam_id}] Camera opened successfully.")
    
    # Per-camera state
    next_pid = 0
    tracks = {}
    last_alert_saved = {}
    alert_count = 0
    
    prev_frame_time = 0
    smoothed_fps = 0.0
    last_live_frame_write = 0.0
    frame_index = 0
    last_results = []
    
    def should_alert(alert_key, cooldown=5):
        nonlocal last_alert_saved
        now = time.time()
        if alert_key not in last_alert_saved:
            last_alert_saved[alert_key] = 0
        if now - last_alert_saved[alert_key] > cooldown:
            last_alert_saved[alert_key] = now
            return True
        return False
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print(f"[{cam_id}] Frame grab failed, retrying in 2s...")
            time.sleep(2)
            cap.release()
            cap = cv2.VideoCapture(cam_source)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
            continue
        
        frame_index += 1
        
        new_frame_time = time.time()
        fps = 1 / (new_frame_time - prev_frame_time) if prev_frame_time > 0 else 0
        if smoothed_fps == 0:
            smoothed_fps = fps
        else:
            smoothed_fps = (FPS_SMOOTHING * smoothed_fps) + ((1 - FPS_SMOOTHING) * fps)
        prev_frame_time = new_frame_time
        
        current_time = time.time()
        
        # Run YOLO detection at intervals
        if frame_index % DETECTION_INTERVAL == 0 or not last_results:
            last_results = model(
                frame,
                verbose=False,
                imgsz=MODEL_IMGSZ,
                classes=TARGET_CLASS_IDS if TARGET_CLASS_IDS else None,
                max_det=MAX_DETECTIONS_PER_FRAME,
            )
        results = last_results
        
        # ── SHOPLIFTING MODEL DETECTION ──
        if frame_index % DETECTION_INTERVAL == 0:
            shoplift_results = shoplift_model(
                frame,
                verbose=False,
                imgsz=MODEL_IMGSZ,
                conf=0.45,
            )
            for sr in shoplift_results:
                for box in sr.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    label = shoplift_model.names[cls_id]
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    if label == 'shoplifting':
                        # Draw red alert box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                        cv2.putText(frame, f"SHOPLIFTING {conf:.0%}", (x1, y1 - 15),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                        # Flashing warning banner
                        if int(time.time() * 2) % 2 == 0:
                            cv2.rectangle(frame, (0, frame.shape[0] - 40), (frame.shape[1], frame.shape[0]), (0, 0, 200), -1)
                            cv2.putText(frame, "!! SHOPLIFTING DETECTED !!",
                                        (frame.shape[1] // 2 - 200, frame.shape[0] - 12),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                        if should_alert(f'shoplifting', cooldown=10):
                            save_alert("Shoplifting Detected (AI Model)", conf, frame, cam_id, cam_name)
                            alert_count += 1
        
        current_persons = []
        current_bags = []
        current_bottles = []
        
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = model.names[cls_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                height = y2 - y1
                
                if label == 'person' and conf > PERSON_CONF_THRESHOLD:
                    current_persons.append({'box': (x1, y1, x2, y2), 'cx': cx, 'cy': cy, 'conf': conf, 'h': height})
                elif label in ['backpack', 'handbag', 'suitcase']:
                    current_bags.append({'box': (x1, y1, x2, y2), 'cx': cx, 'cy': cy, 'conf': conf})
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(frame, f"Bag {conf:.0%}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                elif label in ['bottle', 'cup', 'bowl']:
                    current_bottles.append({'box': (x1, y1, x2, y2), 'cx': cx, 'cy': cy, 'conf': conf})
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    cv2.putText(frame, f"Food/Drink {conf:.0%}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # ── CENTROID TRACKING ──
        assigned_pids = set()
        for p in current_persons:
            best_pid = None
            min_dist = float('inf')
            
            for pid, tinfo in tracks.items():
                if pid in assigned_pids:
                    continue
                dist = math.hypot(p['cx'] - tinfo['cx'], p['cy'] - tinfo['cy'])
                if dist < min_dist and dist < MAX_DIST:
                    min_dist = dist
                    best_pid = pid
                    
            if best_pid is not None:
                tracks[best_pid]['cx'] = p['cx']
                tracks[best_pid]['cy'] = p['cy']
                tracks[best_pid]['last_seen'] = current_time
                tracks[best_pid]['box'] = p['box']
                tracks[best_pid]['conf'] = p['conf']
                tracks[best_pid]['h'] = p['h']
                assigned_pids.add(best_pid)
            else:
                pid = next_pid
                next_pid += 1
                tracks[pid] = {
                    'cx': p['cx'], 'cy': p['cy'], 'last_seen': current_time,
                    'box': p['box'], 'conf': p['conf'], 'h': p['h'],
                    'timers': {'loiter': current_time, 'trial': None, 'crouch': None, 'bag': None, 'eating': None}
                }
                assigned_pids.add(pid)
                
        # Remove old tracks
        tracks = {pid: tinfo for pid, tinfo in tracks.items() if current_time - tinfo['last_seen'] < TRACK_MAX_AGE}
        
        # ── PROCESS EACH PERSON ──
        for pid, tinfo in tracks.items():
            if pid not in assigned_pids:
                continue
                
            x1, y1, x2, y2 = tinfo['box']
            conf = tinfo['conf']
            cx = tinfo['cx']
            h = tinfo['h']
            timers = tinfo['timers']
            
            # 1. Loitering
            time_in_frame = current_time - timers['loiter']
            if time_in_frame < 5:
                color = (0, 255, 0)
                status = f"P{pid} Normal"
            elif time_in_frame < LOITER_TIME:
                color = (0, 165, 255)
                status = f"P{pid} Watching"
            else:
                color = (0, 0, 255)
                status = f"P{pid} LOITER!"
                if should_alert(f'loiter_{pid}'):
                    save_alert("Loitering Detected", conf, frame, cam_id, cam_name)
                    alert_count += 1
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{status} {time_in_frame:.0f}s", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # 2. Trial Room Zone
            if cx > TRIAL_ZONE_X:
                if timers['trial'] is None:
                    timers['trial'] = current_time
                trial_time = current_time - timers['trial']
                
                if trial_time > TRIAL_ROOM_TIME:
                    cv2.putText(frame, f"!! TRIAL ROOM ALERT P{pid} {trial_time:.0f}s !!", (10, 80 + pid*30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
                    if should_alert(f'trial_{pid}'):
                        save_alert("Trial Room — Too Long", conf, frame, cam_id, cam_name)
                        alert_count += 1
            else:
                timers['trial'] = None
                
            cv2.line(frame, (TRIAL_ZONE_X, 0), (TRIAL_ZONE_X, frame.shape[0]), (255, 0, 255), 2)
            cv2.putText(frame, "TRIAL ZONE", (TRIAL_ZONE_X + 5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
            
            # 3. Tag Removal / Crouching
            frame_height = frame.shape[0]
            person_ratio = h / frame_height
            
            if person_ratio < 0.35 and person_ratio > 0.10:
                if timers['crouch'] is None:
                    timers['crouch'] = current_time
                crouch_time = current_time - timers['crouch']
                
                if crouch_time > CROUCH_TIME:
                    cv2.putText(frame, f"!! TAG REMOVAL P{pid} {crouch_time:.0f}s !!", (10, 110 + pid*30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    if should_alert(f'crouch_{pid}'):
                        save_alert("Tag Removal Suspicious", conf, frame, cam_id, cam_name)
                        alert_count += 1
            else:
                timers['crouch'] = None
                
            # 4. Bag Association
            bag_near = False
            for bag in current_bags:
                dist = math.hypot(cx - bag['cx'], tinfo['cy'] - bag['cy'])
                if dist < 150:
                    bag_near = True
                    break
            
            if bag_near:
                if timers['bag'] is None:
                    timers['bag'] = current_time
                bag_time = current_time - timers['bag']
                if bag_time > BAG_ALERT_TIME:
                    cv2.putText(frame, f"!! BAG CONCEAL ALERT P{pid} !!", (10, 140 + pid*30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    if should_alert(f'bag_{pid}'):
                        save_alert("Bag Concealment Suspicious", conf, frame, cam_id, cam_name)
                        alert_count += 1
            else:
                timers['bag'] = None
                
            # 5. Eating Association
            bottle_near = False
            for bottle in current_bottles:
                dist = math.hypot(cx - bottle['cx'], tinfo['cy'] - bottle['cy'])
                if dist < 120:
                    bottle_near = True
                    break
                    
            if bottle_near:
                if timers['eating'] is None:
                    timers['eating'] = current_time
                eating_time = current_time - timers['eating']
                if eating_time > 2:
                    cv2.putText(frame, f"!! EATING IN STORE P{pid} !!", (10, 170 + pid*30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    if should_alert(f'eating_{pid}'):
                        save_alert("In-Store Eating Detected", conf, frame, cam_id, cam_name)
                        alert_count += 1
            else:
                timers['eating'] = None
        
        # ── TOP BAR ──
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 0), -1)
        cv2.putText(frame, f"SIG [{cam_id}] | Alerts: {alert_count}", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        active_tracks = len(assigned_pids)
        info_text = f"Tracks: {active_tracks} | FPS: {int(smoothed_fps)}"
        text_size = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        rx = frame.shape[1] - text_size[0] - 10
        cv2.putText(frame, info_text, (rx, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Save frame for dashboard live feed (each camera writes its own file)
        if current_time - last_live_frame_write >= LIVE_FRAME_WRITE_INTERVAL:
            temp_path = f"screenshots/latest_frame_{cam_id}_tmp.jpg"
            final_path = f"screenshots/latest_frame_{cam_id}.jpg"
            # Also write a generic latest_frame.jpg for the first/default camera
            if cv2.imwrite(temp_path, frame):
                os.replace(temp_path, final_path)
                # First camera also writes to default path for backward compatibility
                if cam_id == CAMERAS[0]["id"]:
                    temp_default = "screenshots/latest_frame_tmp.jpg"
                    if cv2.imwrite(temp_default, frame):
                        os.replace(temp_default, "screenshots/latest_frame.jpg")
                last_live_frame_write = current_time
        
        # Show local window (optional, can be disabled for headless servers)
        cv2.imshow(f"SIG - {cam_name}", frame)
        
        if cv2.waitKey(1) == ord('q'):
            break
    
    cap.release()
    cv2.destroyWindow(f"SIG - {cam_name}")
    print(f"[{cam_id}] Camera stopped. Alerts: {alert_count}")


# ══════════════════════════════════════════════════
#  MAIN — LAUNCH ALL CAMERAS
# ══════════════════════════════════════════════════
if __name__ == "__main__":
    if len(CAMERAS) == 0:
        print("ERROR: No cameras configured. Edit CAMERAS list in sig_main.py")
        exit(1)
    
    if len(CAMERAS) == 1:
        # Single camera — run in main thread (simpler, supports cv2.imshow)
        print(f"Single camera mode: {CAMERAS[0]['name']}")
        camera_worker(CAMERAS[0])
    else:
        # Multi-camera — each in its own thread
        print(f"Multi-camera mode: {len(CAMERAS)} cameras")
        threads = []
        for cam_cfg in CAMERAS:
            t = Thread(target=camera_worker, args=(cam_cfg,), daemon=True)
            t.start()
            threads.append(t)
            print(f"  → Thread started for [{cam_cfg['id']}] {cam_cfg['name']}")
        
        print("\nAll cameras running. Press Ctrl+C to stop.\n")
        try:
            for t in threads:
                t.join()
        except KeyboardInterrupt:
            print(f"\nShutting down. Total alerts across all cameras: {total_alert_count}")
    
    cv2.destroyAllWindows()
    print(f"\nSession complete! Total alerts: {total_alert_count}")
    print(f"Log: {log_file}")