import cv2
import numpy as np
import pygame
from collections import deque
from fastdtw import fastdtw
from utils import get_pose_landmarks, apply_chroma_key

VIDEO_GATO_PATH = "assets/scuba_cat.mp4"
AUDIO_PATH = "assets/scuba_audio.mp3"
SCORE_THRESHOLD = 200.0

pygame.mixer.init()
scuba_sound = pygame.mixer.Sound(AUDIO_PATH)
is_playing_audio = False

print("Analizando video del gato...")
cap_cat = cv2.VideoCapture(VIDEO_GATO_PATH)
cat_sequence, cat_frames = [], []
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

print("Webcam activa con audio listo. ¡Dale!")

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

    cv2.imshow('Scuba Detector Audio Edition', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

pygame.mixer.quit()
cap_user.release()
cv2.destroyAllWindows()