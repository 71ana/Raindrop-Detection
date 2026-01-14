import cv2
from tkinter import Tk, filedialog as fd
from detection import detect_raindrops, resize_image, estimate_intensity
from detection_video import RaindropDetectorVideo

Tk().withdraw()

file_path = fd.askopenfilename(title="Select Image or Video", filetypes=[("Media Files", "*.jpg *.jpeg *.png *.mp4 *.avi *.mov")])

if not file_path:
    print("No file selected.")
    exit()

is_video = file_path.lower().endswith(('.mp4', '.avi', '.mov'))

if is_video:
    cap = cv2.VideoCapture(file_path)
    
    if not cap.isOpened():
        print("Error loading video.")
        exit()
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {file_path.split('/')[-1]}")
    print(f"FPS: {fps:.1f} | Total frames: {total_frames}")
    print("\nControls:")
    print("  'q' = Quit")
    print("  'p' = Pause/Resume")
    print("  't' = Toggle temporal smoothing")
    print("  'f' = Toggle optical flow visualization")
    
    detector = RaindropDetectorVideo(temporal_window=3)
    
    paused = False
    use_temporal = True
    show_flow = False
    frame_count = 0
    prev_frame = None
    
    delay = max(1, int(1000 / fps)) if fps > 0 else 30
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print(f"\nVideo completed. Processed {frame_count} frames.")
                break
            
            frame_count += 1
            frame_resized = resize_image(frame)
            
            mask, contours = detector.detect_raindrops(frame_resized, use_temporal=use_temporal)
            intensity, coverage = detector.estimate_intensity(contours, frame_resized.shape)
            direction, motion_mag = None, None

            if prev_frame is not None:
                direction, motion_mag = detector.compute_motion_direction(frame_resized, prev_frame, mask)
            
            frame_vis = frame_resized.copy()
            cv2.drawContours(frame_vis, contours, -1, (0, 255, 0), 2)
            
            cv2.putText(frame_vis, f"Droplets: {len(contours)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(frame_vis, f"Intensity: {intensity} ({coverage:.1f}%)", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            if direction:
                motion_text = f"Motion: {direction}"
                if motion_mag:
                    motion_text += f" ({motion_mag:.1f})"
                cv2.putText(frame_vis, motion_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
            
            cv2.putText(frame_vis, f"Frame: {frame_count}/{total_frames}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            mode_text = f"Temporal: {'ON' if use_temporal else 'OFF'} | Flow: {'ON' if show_flow else 'OFF'}"
            cv2.putText(frame_vis, mode_text, (10, frame_vis.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            cv2.imshow("Raindrop Detection", frame_vis)
            cv2.imshow("Detection Mask", mask)
            
            if show_flow and prev_frame is not None:
                gray_curr = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
                gray_prev = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
                flow = cv2.calcOpticalFlowFarneback(gray_prev, gray_curr, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                flow_vis = detector.visualize_optical_flow(flow, frame_resized.shape, mask)
                cv2.imshow("Optical Flow", flow_vis)
            
            prev_frame = frame_resized.copy()
        
        key = cv2.waitKey(delay) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
        elif key == ord('t'):
            use_temporal = not use_temporal
        elif key == ord('f'):
            show_flow = not show_flow
            if not show_flow:
                try:
                    cv2.destroyWindow("Optical Flow")
                except:
                    pass
    
    cap.release()
    cv2.destroyAllWindows()

else:
    img = cv2.imread(file_path)
    
    if img is None:
        print("Error loading image.")
        exit()
    
    print(f"Image: {file_path.split('/')[-1]}")
    
    img_resized = resize_image(img)
    
    mask, contours = detect_raindrops(img_resized, debug=False)
    intensity, coverage = estimate_intensity(contours, img_resized.shape)
    
    print(f"Droplets detected: {len(contours)}")
    print(f"Rain intensity: {intensity} ({coverage:.2f}%)")
    
    img_vis = img_resized.copy()
    cv2.drawContours(img_vis, contours, -1, (0, 255, 0), 2)
    
    cv2.putText(img_vis, f"Droplets: {len(contours)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(img_vis, f"{intensity} ({coverage:.1f}%)", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    cv2.imshow("Original", img_resized)
    cv2.imshow("Detection Mask", mask)
    cv2.imshow("Detected Droplets", img_vis)

    cv2.waitKey(0)
    cv2.destroyAllWindows()