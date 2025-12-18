# Spectral Image Processing and Detection

A Python toolkit for processing hyperspectral image data and performing object detection using YOLO11. This project provides utilities for spectral data processing, visualization, and object detection with bounding box visualization.

## Features

- **Spectral Data Processing**: Load, sort, and deduplicate hyperspectral image channels by wavelength
- **Interactive Visualization**: 
  - Browse through spectral channels with keyboard navigation
  - PCA-based RGB projection for viewing hyperspectral data
  - Random RGB generation for false-color visualization and feature exploration
  - Interactive channel selection with scrollable wavelength list
  - Real-time Gaussian lowpass filtering
  - Integrated YOLO11 object detection with live bounding boxes
- **Object Detection**: YOLO11-based object detection with configurable confidence thresholds
- **PyTorch Integration**: Uses PyTorch tensors for efficient data handling

## Installation

### Prerequisites

- Python 3.8 or higher
- pip

### Setup

1. Clone or navigate to the project directory:
```bash
cd spectral
```

2. Create a virtual environment (recommended):
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
spectral/
├── detection/              # Object detection module
│   ├── __init__.py
│   └── yolo_detector.py   # YOLO11 detector class
├── process/                # Spectral data processing
│   ├── __init__.py
│   └── spectral_utils.py  # Wavelength sorting, deduplication, and PCA
├── visualization/          # Visualization tools
│   └── visualizer.py      # Interactive spectral image viewer with GUI
├── data/                   # Data directory
│   └── *.npz              # Hyperspectral image files
├── requirements.txt        # Python dependencies
├── pyproject.toml         # Project configuration (Black formatter)
└── README.md              # This file
```

## Usage

### 1. Spectral Data Processing

Process hyperspectral images to sort wavelengths and remove duplicate channels:

```python
from process import sort_and_deduplicate_wavelengths

# Load and process spectral data
sorted_cube, sorted_wls = sort_and_deduplicate_wavelengths('data/124020501_align.npz')

print(f"Processed cube shape: {sorted_cube.shape}")
print(f"Number of unique wavelengths: {len(sorted_wls)}")
print(f"Wavelength range: {sorted_wls.min():.1f} - {sorted_wls.max():.1f} nm")
```

**Deduplication Methods:**
- `'first'` (default): Keep the first occurrence of each wavelength
- `'last'`: Keep the last occurrence of each wavelength
- `'mean'`: Average all channels with the same wavelength

```python
# Use different deduplication method
sorted_cube, sorted_wls = sort_and_deduplicate_wavelengths(
    'data/124020501_align.npz',
    deduplication_method='mean'
)
```

**Random RGB Generation:**

Create false-color RGB visualizations by randomly selecting channels:

```python
import numpy as np
import matplotlib.pyplot as plt

# Load processed spectral data
sorted_cube, sorted_wls = sort_and_deduplicate_wavelengths('data/124020501_align.npz')

# Randomly select 3 channels
num_channels = sorted_cube.shape[2]
random_indices = np.random.choice(num_channels, size=3, replace=False)

# Extract and normalize the 3 channels
rgb_image = np.zeros((sorted_cube.shape[0], sorted_cube.shape[1], 3), dtype=np.float32)
for i, ch_idx in enumerate(random_indices):
    channel = sorted_cube[:, :, ch_idx].astype(np.float32)
    channel_norm = (channel - channel.min()) / (channel.max() - channel.min())
    rgb_image[:, :, i] = channel_norm

# Display wavelengths used
print(f"Random RGB channels:")
print(f"  R: {sorted_wls[random_indices[0]]:.1f} nm")
print(f"  G: {sorted_wls[random_indices[1]]:.1f} nm")
print(f"  B: {sorted_wls[random_indices[2]]:.1f} nm")

# Save the image
plt.imsave('random_rgb.png', rgb_image)
```

**PCA Conversion:**

Convert hyperspectral images to RGB using Principal Component Analysis:

```python
from process import pca_to_rgb
import numpy as np

# Load processed spectral data
sorted_cube, sorted_wls = sort_and_deduplicate_wavelengths('data/124020501_align.npz')

# Convert to RGB using PCA (returns PyTorch tensor)
rgb_image = pca_to_rgb(sorted_cube, n_components=3)

# Convert to numpy for saving
rgb_numpy = rgb_image.numpy()

# Save as image
import matplotlib.pyplot as plt
plt.imsave('pca_rgb.png', rgb_numpy)
```

### 2. Interactive Spectral Visualization

Browse through spectral channels interactively with advanced processing and visualization features:

```bash
python visualization/visualizer.py data/124020501_align.npz
```

#### Keyboard Controls
- **← Left Arrow**: Previous channel (in channel mode) or generate new random RGB
- **→ Right Arrow**: Next channel (in channel mode) or generate new random RGB
- **Q**: Quit

#### Interactive Features

**Channel Selection (Left Panel)**
- Scrollable list of all wavelengths with checkboxes
- All channels are selected by default
- Uncheck wavelengths to exclude them from visualization
- Only checked channels are used for display and PCA computation

**Visualization Options (Right Panel)**
- **PCA (channels)**: Toggle between individual channel view and PCA-projected RGB visualization
  - PCA converts multi-channel hyperspectral data into a 3-channel RGB image
  - Useful for viewing all spectral information at once
  - Updates dynamically based on selected channels
  
- **Random RGB**: Generate random false-color RGB visualizations
  - Randomly selects 3 channels from the selected wavelengths
  - Displays them as R, G, B channels with wavelength labels
  - Press ← or → arrow keys to generate new random combinations
  - Great for exploring different channel combinations to find interesting features
  - Mutually exclusive with PCA mode

**Image Processing (Right Panel)**
- **Lowpass filter (gaussian)**: Apply Gaussian smoothing to reduce noise
  - Adjustable standard deviation (stddev) parameter
  - Real-time preview with 500ms debouncing
  - Press Enter for immediate update
  - Applied to all channels before visualization

**Object Detection (Right Panel)**
- **Detect objects**: Enable YOLO11-based object detection
  - Runs on the currently displayed image (either channel or PCA RGB)
  - Draws bounding boxes around detected objects
  - Shows class labels and confidence scores
- **Confidence**: Set detection threshold (0.0 to 1.0)
  - Only objects with confidence above this threshold are displayed
  - Default: 0.25
  - Updates with 500ms debouncing or immediately on Enter key

#### How It Works

The visualizer automatically:
- Loads and processes the .npz file
- Sorts wavelengths in increasing order
- Removes duplicate channels
- Normalizes each channel for optimal display
- Computes PCA projection for RGB visualization
- Applies selected filters and processing in real-time
- Shows current channel number and wavelength

### 3. Object Detection with YOLO11

Perform object detection on images with configurable confidence thresholds:

```python
from detection import YOLODetector

# Initialize detector with a YOLO11 model
detector = YOLODetector('yolo11n.pt')  # or path to custom model

# Detect objects with confidence threshold
result_image = detector.detect(
    'path/to/image.jpg',
    confidence=0.5  # Only show detections above 50% confidence
)

# Save the result
result_image = detector.detect(
    'path/to/image.jpg',
    confidence=0.5,
    save_path='output.jpg'
)
```

**Input Formats:**
- File paths (string or Path)
- PyTorch tensors
- PIL Images

**Output:**
- Returns a PyTorch tensor with bounding boxes drawn
- Optionally saves the result image

**Batch Processing:**
```python
# Process multiple images
images = ['image1.jpg', 'image2.jpg', 'image3.jpg']
results = detector.detect_batch(
    images,
    confidence=0.5,
    save_dir='output_dir'
)
```

## Data Format

The project expects `.npz` files containing hyperspectral image data with the following structure:

- **`cube`**: 3D numpy array of shape `(H, W, C)` where:
  - `H`: Image height
  - `W`: Image width
  - `C`: Number of spectral channels
- **`wls`**: 1D numpy array of shape `(C,)` containing wavelength values in nanometers

Example:
```python
import numpy as np

data = np.load('data/124020501_align.npz')
cube = data['cube']  # Shape: (1024, 1280, 53)
wls = data['wls']   # Shape: (53,)
```

## Dependencies

- **ultralytics** (>=8.0.0): YOLO11 model loading and inference
- **torch** (>=1.12.0): PyTorch for tensor operations and PCA
- **Pillow** (>=8.0.0): Image processing
- **opencv-python** (>=4.5.0): Image I/O and processing
- **matplotlib** (>=3.5.0): Visualization and plotting
- **scipy** (>=1.10.0): Scientific computing (Gaussian filtering)

**Development Dependencies:**
- **black** (>=23.0.0): Python code formatter

Note: `numpy` is installed as a transitive dependency of `opencv-python`, `torch`, and `scipy`.

## Examples

### Complete Workflow

```python
from process import sort_and_deduplicate_wavelengths, pca_to_rgb
from detection import YOLODetector
import numpy as np
from scipy.ndimage import gaussian_filter

# 1. Process spectral data
cube, wavelengths = sort_and_deduplicate_wavelengths('data/124020501_align.npz')
print(f"Loaded {cube.shape[2]} channels, wavelengths: {wavelengths.min():.1f}-{wavelengths.max():.1f} nm")

# 2. Apply Gaussian filtering to reduce noise
filtered_cube = np.zeros_like(cube)
for i in range(cube.shape[2]):
    filtered_cube[:, :, i] = gaussian_filter(cube[:, :, i], sigma=2.0)

# 3. Convert to RGB using PCA
rgb_image = pca_to_rgb(filtered_cube, n_components=3)
print(f"PCA RGB image shape: {rgb_image.shape}")

# 4. Perform object detection on the RGB image
detector = YOLODetector('yolo11n.pt')
result = detector.detect(rgb_image, confidence=0.5)
print("Object detection completed with bounding boxes")

# 5. Or work with individual channels
import cv2
import matplotlib.pyplot as plt

# Extract and save a specific channel
channel_idx = 25  # Middle channel
single_channel = filtered_cube[:, :, channel_idx]
wavelength = wavelengths[channel_idx]

# Normalize for display
normalized = (single_channel - single_channel.min()) / (single_channel.max() - single_channel.min())
plt.imsave(f'channel_{wavelength:.1f}nm.png', normalized, cmap='gray')

# Detect objects on single channel (converted to RGB for YOLO)
channel_rgb = cv2.cvtColor((normalized * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
result_channel = detector.detect(channel_rgb, confidence=0.5)
```

### Interactive Visualization Workflow

For quick exploration and analysis, use the interactive visualizer:

```bash
# Launch the visualizer
python visualization/visualizer.py data/124020501_align.npz
```

Then:
1. **Browse channels** using arrow keys to find interesting wavelengths
2. **Toggle PCA** to see the RGB composite view of all selected channels
3. **Enable Random RGB** and press arrow keys to explore different false-color combinations
   - Useful for finding channel combinations that highlight specific features
   - Each arrow press generates a new random RGB from selected wavelengths
4. **Select specific wavelengths** by unchecking unwanted channels in the left panel
5. **Apply Gaussian filter** to reduce noise (try stddev values between 1.0 and 3.0)
6. **Enable object detection** to identify objects in real-time
7. **Adjust confidence** threshold to filter detection results
