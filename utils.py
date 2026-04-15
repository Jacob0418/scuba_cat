import cv2
import mediapipe as mp
from mediapipe.python.solutions import pose as mp_pose 
import numpy as np
pose = mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7)
LANDMARK_INDICES = [11, 12, 13, 14, 15, 16]
LOWER_GREEN = np.array([35, 40, 40])
UPPER_GREEN = np.array([90, 255, 255])

def get_pose_landmarks(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    
    if not results.pose_landmarks:
        return None
    
    landmarks = []
    for index in LANDMARK_INDICES:
        lm = results.pose_landmarks.landmark[index]
        landmarks.append([lm.x, lm.y])
    
    landmarks = np.array(landmarks)
    shoulder_center = (landmarks[0] + landmarks[1]) / 2.0
    return (landmarks - shoulder_center).flatten()

def apply_chroma_key(target_img, overlay_img, pos=(50, 50)):
    hsv = cv2.cvtColor(overlay_img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_GREEN, UPPER_GREEN)
    mask_inv = cv2.bitwise_not(mask)
    
    h, w = overlay_img.shape[:2]
    x, y = pos
    
    if y + h > target_img.shape[0] or x + w > target_img.shape[1]:
        return target_img

    roi = target_img[y:y+h, x:x+w]
    
    if roi.shape[:2] == (h, w):
        img_bg = cv2.bitwise_and(roi, roi, mask=mask)
        img_fg = cv2.bitwise_and(overlay_img, overlay_img, mask=mask_inv)
        target_img[y:y+h, x:x+w] = cv2.add(img_bg, img_fg)
    
    return target_img