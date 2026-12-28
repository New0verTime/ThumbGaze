import threading
import time
import cv2
import numpy as np
import mediapipe as mp
import pyautogui
from pynput import mouse, keyboard
import tkinter as tk
from src.gaze_overlay import GazeOverlay
from gaze import SimpleGazeProcessor 
latest_gaze = None
data_lock = threading.Lock() 
running = True
is_calibrating_flag = False
target_cursor_pos = None
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()
last_click_time = 0
mouse_down_pos = None

DOUBLE_CLICK_TIME = 0.30
DRAG_THRESHOLD = 5
is_trigger_pressed = False
has_teleported_this_press = False
trigger_type = None
suppress_caps_event = False
kb_controller = keyboard.Controller()

mounted_mouse_pos = None

pyautogui.FAILSAFE = False
class GazeDataProvider:
    def get_gaze_position(self):
        with data_lock:
            return latest_gaze if latest_gaze else (None, None)
def on_click(x, y, button, pressed):
    global is_calibrating_flag, target_cursor_pos, last_click_time, mouse_down_pos
    if button != mouse.Button.left:
        return
    if pressed:
        mouse_down_pos = (x, y)
        return
    if mouse_down_pos is None:
        return
    dx = x - mouse_down_pos[0]
    dy = y - mouse_down_pos[1]
    dist = (dx**2 + dy**2) ** 0.5
    if dist > DRAG_THRESHOLD:
        return
    now = time.time()
    if now - last_click_time < DOUBLE_CLICK_TIME:
        return
    last_click_time = now
    with data_lock:
        is_calibrating_flag = True
        target_cursor_pos = (x, y)
    print(f"[MOUSE] Single click at ({x}, {y})")
def on_key_press(key):
    global is_trigger_pressed, trigger_type, suppress_caps_event, mounted_mouse_pos
    if suppress_caps_event and key == keyboard.Key.caps_lock:
        return
    if key in (keyboard.Key.alt_l, keyboard.Key.alt_r, keyboard.Key.alt):
        if not is_trigger_pressed:
            is_trigger_pressed = True
            trigger_type = 'alt'
            mounted_mouse_pos = pyautogui.position() # CHỤP NGAY LẬP TỨC
    elif key == keyboard.Key.caps_lock:
        if not is_trigger_pressed:
            is_trigger_pressed = True
            trigger_type = 'caps'
            mounted_mouse_pos = pyautogui.position() # CHỤP NGAY LẬP TỨC

def on_key_release(key):
    global is_trigger_pressed, has_teleported_this_press, trigger_type, suppress_caps_event, mounted_mouse_pos
    if suppress_caps_event and key == keyboard.Key.caps_lock:
        suppress_caps_event = False
        return

    is_target_key = False
    if trigger_type == 'alt' and key in (keyboard.Key.alt_l, keyboard.Key.alt_r, keyboard.Key.alt):
        is_target_key = True
    elif trigger_type == 'caps' and key == keyboard.Key.caps_lock:
        is_target_key = True

    if is_target_key:
        if is_trigger_pressed and not has_teleported_this_press and mounted_mouse_pos is not None:
            current_pos = pyautogui.position()
            dist = ((current_pos[0] - mounted_mouse_pos[0])**2 + (current_pos[1] - mounted_mouse_pos[1])**2) ** 0.5
            if dist > 2: # MOVEMENT_THRESHOLD
                with data_lock:
                    c_gaze = latest_gaze
                if c_gaze:
                    pyautogui.moveTo(c_gaze[0], c_gaze[1], _pause=False)
                    has_teleported_this_press = True
                    print(f"[MAGIC] Fallback Teleport (Fast Release) to ({c_gaze[0]:.0f}, {c_gaze[1]:.0f})!")
        is_trigger_pressed = False

        if has_teleported_this_press:
            if trigger_type == 'alt':
                kb_controller.tap(keyboard.Key.ctrl)
                print("[HOTKEY] Tapped Ctrl to mask Alt menu.")
            elif trigger_type == 'caps':
                suppress_caps_event = True
                kb_controller.tap(keyboard.Key.caps_lock)
                print("[HOTKEY] Tapped CapsLock to revert state.")
                
        has_teleported_this_press = False 
        trigger_type = None
        mounted_mouse_pos = None

# ==========================================
# 3. THREAD 1: AI ĐỌC CAMERA
# ==========================================
def gaze_worker():
    global latest_gaze, running, is_calibrating_flag, target_cursor_pos
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path='src/face_landmarker.task'),
        running_mode=VisionRunningMode.IMAGE,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1
    )
    face_landmarker = FaceLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(0)
    screen_info = {'width': 1920, 'height': 1080, 'width_cm': 34.535, 'height_cm': 19.426}
    cam_matrix = np.array([[612.28042655, 0., 322.13627706], [0., 612.14630351, 244.52982903], [0., 0., 1.]]) 
    dist_coeffs = np.array([-2.40739684e-01,  1.06958606e+00,  3.31577113e-03, -1.52989292e-03, -1.73781375e+00])
    processor = SimpleGazeProcessor('src\\epoch_18_iter_3000.pkl', cam_matrix, dist_coeffs, screen_info)
    while running:
        ret, frame = cap.read()
        if not ret: continue
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = face_landmarker.detect(mp_image).face_landmarks
        gaze_coords = None
        with data_lock:
            do_calib = is_calibrating_flag
            c_pos = target_cursor_pos
            is_calibrating_flag = False
        if do_calib and c_pos is not None:
            processor.start_calibration(c_pos)
        if results:
            try:
                gaze_coords = processor.estimate_gaze(frame, results[0])
            except Exception:
                pass
        with data_lock:
            latest_gaze = gaze_coords
    cap.release()

# ==========================================
# 4. THREAD 2: LOGIC ĐIỀU KHIỂN CHUỘT
# ==========================================
def mouse_controller_worker():
    global running, is_trigger_pressed, has_teleported_this_press, trigger_type, mounted_mouse_pos
    MOVEMENT_THRESHOLD = 2 
    EDGE_MARGIN = 10

    
    while running:
        current_mouse_pos = list(pyautogui.position())

        # FIX BUG KẸT CHUỘT Ở RÌA (Mở rộng cho cả Alt và Caps)
        if is_trigger_pressed and not has_teleported_this_press:
            nudged = False
            
            # Xử lý rìa trái/phải
            if current_mouse_pos[0] <= 0: 
                current_mouse_pos[0] = EDGE_MARGIN; nudged = True
            elif current_mouse_pos[0] >= SCREEN_WIDTH - 1: 
                current_mouse_pos[0] = SCREEN_WIDTH - EDGE_MARGIN - 1; nudged = True
                
            # Xử lý rìa trên/dưới
            if current_mouse_pos[1] <= 0: 
                current_mouse_pos[1] = EDGE_MARGIN; nudged = True
            elif current_mouse_pos[1] >= SCREEN_HEIGHT - 1: 
                current_mouse_pos[1] = SCREEN_HEIGHT - EDGE_MARGIN - 1; nudged = True
                
            if nudged:
                pyautogui.moveTo(current_mouse_pos[0], current_mouse_pos[1], _pause=False)
                if mounted_mouse_pos is not None:
                    mounted_mouse_pos = list(current_mouse_pos)

        dist = 0
        if is_trigger_pressed and not has_teleported_this_press and mounted_mouse_pos is not None:
            dx = current_mouse_pos[0] - mounted_mouse_pos[0]
            dy = current_mouse_pos[1] - mounted_mouse_pos[1]
            dist = (dx**2 + dy**2)**0.5
        
        with data_lock:
            current_gaze = latest_gaze
            
        # Nếu chuột có dịch chuyển (hành động "vuốt")
        if dist > MOVEMENT_THRESHOLD:
            if is_trigger_pressed and not has_teleported_this_press and current_gaze is not None:
                # Teleport ngay lập tức
                pyautogui.moveTo(current_gaze[0], current_gaze[1], _pause=False)
                
                t_name = "Alt" if trigger_type == 'alt' else "Caps"
                print(f"[MAGIC] {t_name}-Teleport to ({current_gaze[0]:.0f}, {current_gaze[1]:.0f})!")
                
                # Đánh dấu đã teleport
                has_teleported_this_press = True
                mounted_mouse_pos = None
                continue
                
        time.sleep(0.016)

# ==========================================
# 5. MAIN THREAD: CHỈ CHẠY GIAO DIỆN (TKINTER)
# ==========================================
def main():
    global running
    mouse_listener = mouse.Listener(on_click=on_click)
    mouse_listener.start()
    key_listener = keyboard.Listener(on_press=on_key_press, on_release=on_key_release)
    key_listener.start()
    
    t_ai = threading.Thread(target=gaze_worker, daemon=True)
    t_ai.start()
    t_mouse = threading.Thread(target=mouse_controller_worker, daemon=True)
    t_mouse.start()
    
    time.sleep(2) 
    root = tk.Tk()
    root.withdraw() 
    provider = GazeDataProvider()
    overlay = GazeOverlay(gaze_processor=provider, hide_distance=50)

    def update_ui_loop():
        if running:
            overlay.update_once()
            root.after(20, update_ui_loop) 
        else:
            root.quit()
            
    root.after(20, update_ui_loop)
    
    try:
        root.mainloop() 
    except KeyboardInterrupt:
        pass
    finally:
        print("[MAIN] Đang tắt chương trình...")
        running = False
        overlay.close()
        t_ai.join()
        t_mouse.join()
        mouse_listener.stop() 
        key_listener.stop()

if __name__ == "__main__":
    main()