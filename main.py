import cv2
import numpy as np
import pygame
import sys
import os
from collections import deque
from fastdtw import fastdtw
from utils import get_pose_landmarks, apply_chroma_key

def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# --- CONFIGURACIÓN ---
WINDOW_NAME = 'Scuba Detector Audio Edition'
VIDEO_GATO_PATH = resource_path("assets/scuba_cat.mp4")
AUDIO_PATH = resource_path("assets/scuba_audio.mp3")
SCORE_THRESHOLD = 200.0

pygame.mixer.init()
try:
    scuba_sound = pygame.mixer.Sound(AUDIO_PATH)
except FileNotFoundError:
    print(f"Error: No se encontró el archivo de audio en {AUDIO_PATH}")
    sys.exit()

is_playing_audio = False

print("Analizando video del gato...")
cap_cat = cv2.VideoCapture(VIDEO_GATO_PATH)
cat_sequence, cat_frames = [], []

if not cap_cat.isOpened():
    print(f"Error: No se pudo abrir el video en {VIDEO_GATO_PATH}")
    sys.exit()

while cap_cat.isOpened():
    ret, frame = cap_cat.read()
    if not ret: break
    lms = get_pose_landmarks(frame)
    if lms is not None:
        cat_sequence.append(lms)
        cat_frames.append(cv2.resize(frame, (200, 350)))
cap_cat.release()

cat_sequence = np.array(cat_sequence)
num_cat_frames = len(cat_sequence)

cap_user = cv2.VideoCapture(0)
user_buffer = deque(maxlen=num_cat_frames)
current_frame_idx = 0

print("Webcam activa. Presiona 'q' o cierra la ventana para salir.")

cv2.namedWindow(WINDOW_NAME)

while cap_user.isOpened():
    ret, frame = cap_user.read()
    if not ret: break
    
    frame = cv2.flip(frame, 1)
    user_lms = get_pose_landmarks(frame)
    
    active = False
    if user_lms is not None:
        user_buffer.append(user_lms)
        if len(user_buffer) >= num_cat_frames // 2:
            dist, _ = fastdtw(np.array(user_buffer), cat_sequence, dist=2)
            score = dist / len(user_buffer)
            if score < SCORE_THRESHOLD:
                active = True

    if active:
        if not is_playing_audio:
            scuba_sound.play(loops=-1)
            is_playing_audio = True
            
        frame = apply_chroma_key(frame, cat_frames[current_frame_idx])
        current_frame_idx = (current_frame_idx + 1) % len(cat_frames)
        cv2.putText(frame, "MODO SCUBA ACTIVO", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    else:
        if is_playing_audio:
            scuba_sound.stop()
            is_playing_audio = False
            
        current_frame_idx = 0
        cv2.putText(frame, "Busca el ritmo...", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)

    cv2.imshow(WINDOW_NAME, frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
        break

pygame.mixer.quit()
cap_user.release()
cv2.destroyAllWindows()
sys.exit()