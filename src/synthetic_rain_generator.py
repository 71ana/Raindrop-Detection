import cv2
import numpy as np
from tkinter import Tk, filedialog as fd

def create_realistic_raindrop(size):
    drop = np.zeros((size, size, 4), dtype=np.uint8)
    center = size // 2
    
    y, x = np.ogrid[-center:size-center, -center:size-center]
    dist = np.sqrt(x*x + y*y)
    
    mask = dist < size / 2
    edge_dist = (size / 2) - dist
    
    edge_mask = (edge_dist < size * 0.12) & mask
    inner_mask = (edge_dist >= size * 0.12) & mask
    
    drop[edge_mask, 3] = 255
    intensity = (180 - 100 * (edge_dist[edge_mask] / (size * 0.12))).astype(np.uint8)
    drop[edge_mask, :3] = intensity[:, np.newaxis]
    
    drop[inner_mask, 3] = 140
    brightness = np.random.randint(30, 70, np.sum(inner_mask))
    drop[inner_mask, :3] = brightness[:, np.newaxis]
    
    drop = cv2.GaussianBlur(drop, (3, 3), 0)
    
    highlight_x = center + int(size * 0.25)
    highlight_y = center - int(size * 0.25)
    cv2.circle(drop, (highlight_x, highlight_y), max(3, size // 6), (245, 245, 245, 220), -1)
    
    return drop

def generate_synthetic_raindrops(img: np.ndarray, num_drops: int = 100, drop_size_range: tuple = (10, 40)):
    result = img.copy().astype(float)
    h, w = img.shape[:2]
    
    drops_data = []
    for _ in range(num_drops):
        size = np.random.randint(drop_size_range[0], drop_size_range[1])
        x = np.random.randint(size, w - size)
        y = np.random.randint(size, h - size)
        drops_data.append((x, y, size))
    
    drops_data.sort(key=lambda d: d[2])
    
    for x, y, size in drops_data:
        drop = create_realistic_raindrop(size)
        
        half = size // 2
        y1, y2 = max(0, y - half), min(h, y + half)
        x1, x2 = max(0, x - half), min(w, x + half)
        
        drop_y1 = half - (y - y1)
        drop_y2 = drop_y1 + (y2 - y1)
        drop_x1 = half - (x - x1)
        drop_x2 = drop_x1 + (x2 - x1)
        
        if y2 - y1 <= 0 or x2 - x1 <= 0:
            continue
        
        drop_region = drop[drop_y1:drop_y2, drop_x1:drop_x2]
        
        alpha = drop_region[:, :, 3:4] / 255.0
        
        roi = img[y1:y2, x1:x2].astype(float)
        
        distorted = cv2.GaussianBlur(roi.astype(np.uint8), (3, 3), 0).astype(float)
        brightened = np.clip(distorted * 1.2 + 20, 0, 255)
        
        blended = alpha * drop_region[:, :, :3] + (1 - alpha) * brightened
        result[y1:y2, x1:x2] = blended
    
    result = np.clip(result, 0, 255).astype(np.uint8)
    
    noise = np.random.normal(0, 1.5, result.shape).astype(np.int16)
    result = np.clip(result.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    return result

def interactive_rain_generator():
    Tk().withdraw()
    
    file_path = fd.askopenfilename(title="Select a clean windshield image", filetypes=[("Image Files", "*.jpg *.jpeg *.png")])
    
    if not file_path:
        print("No file selected.")
        return
    
    img = cv2.imread(file_path)
    if img is None:
        print("Error loading image.")
        return
    
    print("Controls:")
    print("  'l' = Light rain")
    print("  'm' = Moderate rain")
    print("  'h' = Heavy rain")
    print("  's' = Save result")
    print("  'r' = Reset")
    print("  'q' = Quit")
    
    current = img.copy()
    
    while True:
        cv2.imshow("Synthetic Rain - Result", current)
        cv2.imshow("Original", img)
        
        key = cv2.waitKey(0) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('l'):
            num_drops = np.random.randint(30, 60)
            current = generate_synthetic_raindrops(img, num_drops, (8, 25))
        elif key == ord('m'):
            num_drops = np.random.randint(80, 150)
            current = generate_synthetic_raindrops(img, num_drops, (10, 35))
        elif key == ord('h'):
            num_drops = np.random.randint(200, 350)
            current = generate_synthetic_raindrops(img, num_drops, (8, 40))
        elif key == ord('r'):
            current = img.copy()
        elif key == ord('s'):
            output_path = file_path.rsplit('.', 1)[0] + '_synthetic_rain.jpg'
            cv2.imwrite(output_path, current)
            print(f"Saved to: {output_path}")
    
    cv2.destroyAllWindows()

if __name__ == "__main__":
    interactive_rain_generator()