# Raindrop Detection and Rain Intensity Estimation

A computer vision system for detecting raindrops on vehicle windshields and estimating rain intensity using classical image processing techniques. The system processes both static images and video sequences, implementing edge detection, morphological operations, optical flow analysis, and synthetic data generation.

## Features

- Static image raindrop detection with multi-criteria filtering
- Real-time video processing with temporal smoothing
- Rain intensity classification (No rain, Light, Moderate, Heavy)
- Motion direction estimation using optical flow
- Synthetic raindrop generation for testing and validation

## Requirements

```
Python 3.12+
OpenCV 4.12+
NumPy 2.2+
```

Install dependencies:
```bash
pip install opencv-python numpy
```

## Project Structure

```
raindrop-detection/
├── data/                    # Sample images and test videos
├── results/                 # Output screenshots and processed images
├── src/
│   ├── detection.py        # Core detection algorithms
│   ├── detection_video.py  # Video processing with temporal smoothing
│   ├── main.py             # Main application entry point
│   └── synthetic_rain_generator.py  # Synthetic rain generation
└── README.md
```

## Usage

### Running Detection

```bash
cd src
python main.py
```

Select an image or video file when prompted. The system automatically detects the file type and applies the appropriate processing pipeline.

### Video Controls

- `q` - Quit
- `p` - Pause/Resume
- `t` - Toggle temporal smoothing
- `f` - Toggle optical flow visualization

### Generating Synthetic Rain

```bash
cd src
python synthetic_rain_generator.py
```

Controls:
- `l` - Light rain (30-60 droplets)
- `m` - Moderate rain (80-150 droplets)
- `h` - Heavy rain (200-350 droplets)
- `s` - Save current result
- `r` - Reset to original
- `q` - Quit

## Methodology

### Detection Pipeline

1. Preprocessing: Grayscale conversion, Gaussian blur, CLAHE contrast enhancement
2. Edge Detection: Canny edge detector with optimized thresholds
3. Morphological Operations: Dilation and closing to connect fragmented edges
4. Contour Filtering: Multi-criteria selection based on area, circularity, aspect ratio, and intensity

### Video Processing

Extends static detection with:
- Frame differencing for motion detection
- Farneback optical flow for dense motion vectors
- Vertical motion filtering to isolate falling droplets
- Temporal averaging across 3-frame window for stability

### Rain Intensity Classification

Classification based on droplet coverage percentage:
- No rain: < 2%
- Light: 2-8%
- Moderate: 8-20%
- Heavy: > 20%

## Technical Details

**Key Algorithms:**
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Canny Edge Detection
- Morphological Operations (Dilation, Closing)
- Farneback Optical Flow
- Temporal Frame Averaging

**Parameters:**
- CLAHE: clipLimit=2.0, tileSize=8x8
- Canny: low=30, high=100
- Optical Flow: pyr_scale=0.5, levels=3, winsize=15
- Temporal window: 3 frames

## Performance

- Detection Rate: 70-85% of visible droplets
- Processing Speed: ~30 FPS on 1280x720 video
- False Positive Rate: Low (multi-criteria filtering)

## Implementation Notes

The system uses classical computer vision techniques without deep learning dependency, making it:
- Computationally efficient for real-time processing
- Fully interpretable with tunable parameters
- Suitable for resource-constrained environments

## Limitations

- Very transparent droplets may be missed due to low edge contrast
- Large droplets sometimes fragment into multiple detections
- Performance degrades with extreme lighting conditions
- Coverage calculation assumes relatively uniform droplet distribution

## Academic Context

Developed for Fundamentals of Computer Vision course, demonstrating practical application of:
- Image filtering and preprocessing
- Edge detection techniques
- Morphological image processing
- Segmentation and contour analysis
- Optical flow estimation
- Temporal video processing

## References

1. OpenCV Documentation - Image Processing and Video Analysis
2. Soboleva, K., & Shipitko, O. (2021). "Raindrops on Windshield: Dataset and Lightweight Gradient-Based Detection Algorithm"
3. Farneback, G. (2003). "Two-Frame Motion Estimation Based on Polynomial Expansion"
