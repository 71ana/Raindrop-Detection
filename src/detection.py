import cv2
import numpy as np

def resize_image(img: np.ndarray, max_width: int = 1280, max_height: int = 720) -> np.ndarray:
    h, w = img.shape[:2]
    
    if w <= max_width and h <= max_height:
        return img
    
    scale = min(max_width / w, max_height / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

def detect_raindrops(img_bgr: np.ndarray, debug: bool = False):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blurred)
    
    edges = cv2.Canny(enhanced, 30, 100)
    
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    edges_dilated = cv2.dilate(edges, kernel_dilate, iterations=1)
    
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(edges_dilated, cv2.MORPH_CLOSE, kernel_close)
    
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    kept_contours = []
    cleaned = np.zeros_like(closed)
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        
        if 15 <= area <= 4000:
            perimeter = cv2.arcLength(cnt, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter ** 2)
                
                x, y, box_w, box_h = cv2.boundingRect(cnt)
                aspect_ratio = float(box_w) / box_h if box_h > 0 else 0
                
                if circularity > 0.20 and 0.25 < aspect_ratio < 4.0:
                    mean_intensity = cv2.mean(gray[y:y+box_h, x:x+box_w])[0]
                    
                    if 50 < mean_intensity < 245:
                        cv2.drawContours(cleaned, [cnt], -1, 255, thickness=cv2.FILLED)
                        kept_contours.append(cnt)
    
    return cleaned, kept_contours

def estimate_intensity(contours, img_shape):
    h, w = img_shape[:2]
    roi_area = (h * 0.8) * (w * 0.9)
    
    drops_area = sum(cv2.contourArea(cnt) for cnt in contours)
    coverage = (drops_area / roi_area) * 100
    
    if coverage < 2:
        intensity = "No rain"
    elif coverage < 8:
        intensity = "Light"
    elif coverage < 20:
        intensity = "Moderate"
    else:
        intensity = "Heavy"
    
    return intensity, coverage