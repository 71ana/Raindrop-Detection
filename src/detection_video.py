import cv2
import numpy as np
from collections import deque
from detection import detect_raindrops, estimate_intensity

class RaindropDetectorVideo:
    def __init__(self, temporal_window: int = 3):
        self.temporal_window = temporal_window
        self.mask_history = deque(maxlen=temporal_window)
        self.prev_gray = None
    
    def detect_raindrops(self, img_bgr: np.ndarray, use_temporal: bool = True, debug: bool = False):
        mask_base, contours_base = detect_raindrops(img_bgr, debug=False)
        
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        
        if self.prev_gray is not None and use_temporal:
            frame_diff = cv2.absdiff(gray, self.prev_gray)
            _, motion_mask = cv2.threshold(frame_diff, 10, 255, cv2.THRESH_BINARY)
            
            flow = cv2.calcOpticalFlowFarneback(self.prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            
            vertical_mask = ((ang > np.pi/4) & (ang < 3*np.pi/4)).astype(np.uint8) * 255
            
            motion_magnitude = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            _, flow_mask = cv2.threshold(motion_magnitude, 15, 255, cv2.THRESH_BINARY)
            
            falling_drops = cv2.bitwise_and(flow_mask, vertical_mask)
            falling_drops = cv2.bitwise_and(falling_drops, motion_mask)
            
            kernel_drop = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            falling_drops = cv2.morphologyEx(falling_drops, cv2.MORPH_CLOSE, kernel_drop)
            
            mask_combined = cv2.bitwise_or(mask_base, falling_drops)
            
            if debug:
                cv2.imshow("Motion-Vertical", vertical_mask)
                cv2.imshow("Motion-Falling Drops", falling_drops)
        else:
            mask_combined = mask_base
        
        if use_temporal and len(self.mask_history) > 0:
            temporal_avg = np.mean(np.array(list(self.mask_history)), axis=0).astype(np.uint8)
            mask_combined = cv2.addWeighted(mask_combined, 0.7, temporal_avg, 0.3, 0)
            _, mask_combined = cv2.threshold(mask_combined, 127, 255, cv2.THRESH_BINARY)
        
        self.mask_history.append(mask_combined.copy())
        self.prev_gray = gray.copy()
        
        contours, _ = cv2.findContours(mask_combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        return mask_combined, contours
    
    def estimate_intensity(self, contours, img_shape):
        return estimate_intensity(contours, img_shape)
    
    def compute_motion_direction(self, img_current, img_prev, mask=None):
        if img_prev is None:
            return None, None
        
        gray_curr = cv2.cvtColor(img_current, cv2.COLOR_BGR2GRAY) if len(img_current.shape) == 3 else img_current
        gray_prev = cv2.cvtColor(img_prev, cv2.COLOR_BGR2GRAY) if len(img_prev.shape) == 3 else img_prev
        
        flow = cv2.calcOpticalFlowFarneback(gray_prev, gray_curr, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        
        if mask is not None:
            mask_norm = (mask > 0).astype(np.uint8)
            flow_x = flow[..., 0] * mask_norm
            flow_y = flow[..., 1] * mask_norm
        else:
            flow_x = flow[..., 0]
            flow_y = flow[..., 1]
        
        mag, ang = cv2.cartToPolar(flow_x, flow_y)
        
        valid_mag = mag[mag > 0.5]
        valid_ang = ang[mag > 0.5]
        
        if len(valid_mag) == 0:
            return "Static", 0.0
        
        mean_mag = np.mean(valid_mag)
        mean_ang = np.mean(valid_ang) * 180 / np.pi
        
        if mean_mag < 1.0:
            direction = "Static"
        elif mean_ang < 45 or mean_ang >= 315:
            direction = "Right"
        elif 45 <= mean_ang < 135:
            direction = "Down"
        elif 135 <= mean_ang < 225:
            direction = "Left"
        else:
            direction = "Up"
        
        return direction, mean_mag
    
    def visualize_optical_flow(self, flow, img_shape, mask=None):
        h, w = img_shape[:2]
        hsv = np.zeros((h, w, 3), dtype=np.uint8)
        hsv[..., 1] = 255
        
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        if mask is not None:
            mag = mag * (mask > 0).astype(float)
        
        hsv[..., 0] = ang * 180 / np.pi / 2
        
        mag_scaled = np.sqrt(mag) * 15
        hsv[..., 2] = cv2.normalize(mag_scaled, None, 0, 255, cv2.NORM_MINMAX)
        hsv[..., 2][mag < 0.3] = 0
        
        flow_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return flow_bgr