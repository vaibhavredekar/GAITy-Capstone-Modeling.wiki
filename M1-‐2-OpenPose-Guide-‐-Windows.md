# OpenPose Python CUDA/cuDNN Tutorial

A comprehensive guide for setting up, installing, and using OpenPose with Python bindings and CUDA acceleration for real-time pose estimation on images and videos.

## Table of Contents
1. [Prerequisites](#prerequisites)
2. [System Requirements](#system-requirements)
3. [Installation](#installation)
4. [Building Python Bindings](#building-python-bindings)
5. [Basic Python Usage](#basic-python-usage)
6. [Processing Images](#processing-images)
7. [Processing Videos](#processing-videos)
8. [Troubleshooting](#troubleshooting)

---

## Prerequisites

### Required Software
- **NVIDIA GPU** with CUDA compute capability ≥ 3.0
- **CUDA Toolkit** (10.0 or higher recommended, 11.x for latest versions)
- **cuDNN** (matching your CUDA version)
- **Python** (3.7, 3.8, or 3.9 recommended)
- **Visual Studio 2019** (Windows) or **GCC 7+** (Linux)
- **CMake** (3.12 or higher)
- **OpenCV** (3.x or 4.x)

### Python Packages
- numpy
- opencv-python
- matplotlib (optional, for visualization)

---

## System Requirements

### Minimum Hardware
- NVIDIA GPU: GTX 1050 or higher
- RAM: 8 GB
- Storage: 5 GB free space

### Recommended Hardware
- NVIDIA GPU: RTX 2060 or higher
- RAM: 16 GB+
- Storage: 10 GB free space

---

## Installation

### Step 1: Install CUDA Toolkit

**Windows:**
1. Download CUDA from [NVIDIA's website](https://developer.nvidia.com/cuda-downloads)
2. Run the installer and follow the prompts
3. Add CUDA to system PATH:
   ```
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.x\bin
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.x\libnvvp
   ```

**Linux (Ubuntu/Debian):**
```bash
# Add NVIDIA package repository
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.0-1_all.deb
sudo dpkg -i cuda-keyring_1.0-1_all.deb
sudo apt-get update

# Install CUDA
sudo apt-get install cuda

# Add to PATH (add to ~/.bashrc)
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

Verify installation:
```bash
nvcc --version
nvidia-smi
```

### Step 2: Install cuDNN

1. Download cuDNN from [NVIDIA's website](https://developer.nvidia.com/cudnn) (requires free account)
2. Extract the archive
3. Copy files to CUDA directory:

**Windows:**
```cmd
copy <cudnn_path>\bin\*.dll "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.x\bin"
copy <cudnn_path>\include\*.h "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.x\include"
copy <cudnn_path>\lib\x64\*.lib "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.x\lib\x64"
```

**Linux:**
```bash
sudo cp cuda/include/cudnn*.h /usr/local/cuda/include
sudo cp cuda/lib64/libcudnn* /usr/local/cuda/lib64
sudo chmod a+r /usr/local/cuda/include/cudnn*.h /usr/local/cuda/lib64/libcudnn*
```

### Step 3: Install Python and Dependencies

```bash
# Create virtual environment (recommended)
python3 -m venv openpose_env
source openpose_env/bin/activate  # Linux
# or
openpose_env\Scripts\activate  # Windows

# Install required packages
pip install numpy opencv-python matplotlib
```

### Step 4: Install OpenCV

```bash
# Already installed with opencv-python
# Or for CUDA-enabled OpenCV (optional, better performance)
pip install opencv-contrib-python

# Verify OpenCV installation
python -c "import cv2; print(cv2.__version__)"
```

---

## Building Python Bindings

### Step 1: Clone Repository

```bash
git clone https://github.com/CMU-Perceptual-Computing-Lab/openpose.git
cd openpose
git submodule update --init --recursive
```

### Step 2: Download Models

```bash
cd models
# Download all models (body, face, hand)
./getModels.sh  # Linux
# or
getModels.bat  # Windows

cd ..
```

### Step 3: Configure with CMake

**Linux:**
```bash
mkdir build
cd build

cmake \
    -DGPU_MODE=CUDA \
    -DUSE_CUDNN=ON \
    -DBUILD_PYTHON=ON \
    -DPYTHON_EXECUTABLE=$(which python3) \
    -DPYTHON_LIBRARY=$(python3 -c "import distutils.sysconfig as sysconfig; print(sysconfig.get_config_var('LIBDIR'))") \
    ..
```

**Windows (PowerShell):**
```powershell
mkdir build
cd build

$pythonPath = (Get-Command python).Source
$pythonDir = Split-Path $pythonPath

cmake -G "Visual Studio 16 2019" -A x64 `
    -DGPU_MODE=CUDA `
    -DUSE_CUDNN=ON `
    -DBUILD_PYTHON=ON `
    -DPYTHON_EXECUTABLE="$pythonPath" `
    -DPYTHON_LIBRARY="$pythonDir\libs" `
    ..
```

### Step 4: Build

**Linux:**
```bash
make -j$(nproc)
```

**Windows:**
```cmd
cmake --build . --config Release -j 8
```

### Step 5: Install Python Module

**Method 1: Copy to site-packages (Recommended)**

```bash
# Linux
cd python/openpose
sudo make install

# Or manually copy
cd ../../build/python/openpose
cp pyopenpose.so /path/to/venv/lib/python3.x/site-packages/
```

**Windows:**
```cmd
cd build\python\openpose\Release
copy pyopenpose.*.pyd C:\path\to\venv\Lib\site-packages\
```

**Method 2: Add to PYTHONPATH**

```bash
# Linux (add to ~/.bashrc)
export PYTHONPATH="${PYTHONPATH}:/path/to/openpose/build/python"

# Windows (add to environment variables)
set PYTHONPATH=%PYTHONPATH%;C:\path\to\openpose\build\python
```

### Step 6: Verify Installation

```python
import sys
sys.path.append('/path/to/openpose/build/python')

try:
    from openpose import pyopenpose as op
    print("OpenPose Python module imported successfully!")
except ImportError as e:
    print(f"Error importing OpenPose: {e}")
```

---

## Basic Python Usage

### Minimal Example

```python
import cv2
from openpose import pyopenpose as op

# Configure OpenPose
params = dict()
params["model_folder"] = "/path/to/openpose/models/"

# Start OpenPose
opWrapper = op.WrapperPython()
opWrapper.configure(params)
opWrapper.start()

# Read image
image = cv2.imread("image.jpg")

# Process
datum = op.Datum()
datum.cvInputData = image
opWrapper.emplaceAndPop(op.VectorDatum([datum]))

# Display result
print("Body keypoints: \n" + str(datum.poseKeypoints))
cv2.imshow("OpenPose", datum.cvOutputData)
cv2.waitKey(0)
```

### Complete Setup Example

```python
import sys
import cv2
import os
from sys import platform
import argparse

# Import OpenPose
try:
    sys.path.append('/path/to/openpose/build/python')
    from openpose import pyopenpose as op
except ImportError as e:
    print(f"Error: {e}")
    print("Cannot import OpenPose library. Check installation.")
    sys.exit(-1)

# Configure OpenPose
params = dict()
params["model_folder"] = "/path/to/openpose/models/"
params["face"] = False
params["hand"] = False
params["net_resolution"] = "368x368"
params["number_people_max"] = 1

# Construct wrapper
opWrapper = op.WrapperPython()
opWrapper.configure(params)
opWrapper.start()

print("OpenPose initialized successfully!")
```

---

## Processing Images

### Single Image Processing

```python
import cv2
from openpose import pyopenpose as op

def process_image(image_path, model_folder):
    # Parameters
    params = dict()
    params["model_folder"] = model_folder
    params["net_resolution"] = "368x368"
    
    # Initialize
    opWrapper = op.WrapperPython()
    opWrapper.configure(params)
    opWrapper.start()
    
    # Read and process image
    image = cv2.imread(image_path)
    datum = op.Datum()
    datum.cvInputData = image
    opWrapper.emplaceAndPop(op.VectorDatum([datum]))
    
    # Get results
    output_image = datum.cvOutputData
    keypoints = datum.poseKeypoints
    
    # Display
    cv2.imshow("OpenPose Output", output_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    return output_image, keypoints

# Usage
image_path = "person.jpg"
model_folder = "/path/to/openpose/models/"
output, keypoints = process_image(image_path, model_folder)

print(f"Detected {keypoints.shape[0]} people")
print(f"Keypoints shape: {keypoints.shape}")
```

### Batch Image Processing

```python
import cv2
import os
import json
from openpose import pyopenpose as op

def process_images_batch(input_dir, output_dir, model_folder):
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "json"), exist_ok=True)
    
    # Configure OpenPose
    params = dict()
    params["model_folder"] = model_folder
    
    opWrapper = op.WrapperPython()
    opWrapper.configure(params)
    opWrapper.start()
    
    # Process all images
    image_files = [f for f in os.listdir(input_dir) 
                   if f.endswith(('.jpg', '.png', '.jpeg'))]
    
    for idx, image_file in enumerate(image_files):
        print(f"Processing {idx+1}/{len(image_files)}: {image_file}")
        
        # Read image
        image_path = os.path.join(input_dir, image_file)
        image = cv2.imread(image_path)
        
        # Process
        datum = op.Datum()
        datum.cvInputData = image
        opWrapper.emplaceAndPop(op.VectorDatum([datum]))
        
        # Save output image
        output_path = os.path.join(output_dir, image_file)
        cv2.imwrite(output_path, datum.cvOutputData)
        
        # Save keypoints as JSON
        keypoints_dict = {
            "people": []
        }
        
        if datum.poseKeypoints is not None:
            for person_idx in range(datum.poseKeypoints.shape[0]):
                person_keypoints = datum.poseKeypoints[person_idx].tolist()
                keypoints_dict["people"].append({
                    "pose_keypoints_2d": person_keypoints
                })
        
        json_path = os.path.join(output_dir, "json", 
                                f"{os.path.splitext(image_file)[0]}.json")
        with open(json_path, 'w') as f:
            json.dump(keypoints_dict, f, indent=2)
    
    print("Batch processing complete!")

# Usage
input_dir = "input_images/"
output_dir = "output_images/"
model_folder = "/path/to/openpose/models/"

process_images_batch(input_dir, output_dir, model_folder)
```

### Extract Specific Keypoints

```python
import cv2
import numpy as np
from openpose import pyopenpose as op

def extract_keypoints(image_path, model_folder):
    # Configure
    params = dict()
    params["model_folder"] = model_folder
    params["model_pose"] = "BODY_25"
    
    opWrapper = op.WrapperPython()
    opWrapper.configure(params)
    opWrapper.start()
    
    # Process
    image = cv2.imread(image_path)
    datum = op.Datum()
    datum.cvInputData = image
    opWrapper.emplaceAndPop(op.VectorDatum([datum]))
    
    if datum.poseKeypoints is not None and len(datum.poseKeypoints) > 0:
        # Get first person's keypoints
        person_keypoints = datum.poseKeypoints[0]
        
        # BODY_25 keypoint indices
        NOSE = 0
        NECK = 1
        RIGHT_SHOULDER = 2
        LEFT_SHOULDER = 5
        RIGHT_HIP = 8
        LEFT_HIP = 11
        
        # Extract specific points
        nose = person_keypoints[NOSE]
        neck = person_keypoints[NECK]
        right_shoulder = person_keypoints[RIGHT_SHOULDER]
        left_shoulder = person_keypoints[LEFT_SHOULDER]
        
        print(f"Nose: x={nose[0]:.2f}, y={nose[1]:.2f}, confidence={nose[2]:.2f}")
        print(f"Neck: x={neck[0]:.2f}, y={neck[1]:.2f}, confidence={neck[2]:.2f}")
        
        # Calculate shoulder width
        shoulder_width = np.linalg.norm(
            right_shoulder[:2] - left_shoulder[:2]
        )
        print(f"Shoulder width: {shoulder_width:.2f} pixels")
        
        return person_keypoints
    else:
        print("No person detected")
        return None

# Usage
keypoints = extract_keypoints("person.jpg", "/path/to/openpose/models/")
```

---

## Processing Videos

### Video File Processing

```python
import cv2
from openpose import pyopenpose as op

def process_video(input_video, output_video, model_folder):
    # Configure OpenPose
    params = dict()
    params["model_folder"] = model_folder
    params["net_resolution"] = "368x368"
    
    opWrapper = op.WrapperPython()
    opWrapper.configure(params)
    opWrapper.start()
    
    # Open video
    cap = cv2.VideoCapture(input_video)
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    frame_count = 0
    
    print(f"Processing video: {total_frames} frames at {fps} FPS")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        print(f"Processing frame {frame_count}/{total_frames}", end='\r')
        
        # Process frame
        datum = op.Datum()
        datum.cvInputData = frame
        opWrapper.emplaceAndPop(op.VectorDatum([datum]))
        
        # Write output
        out.write(datum.cvOutputData)
        
        # Optional: display
        cv2.imshow('OpenPose', datum.cvOutputData)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    print(f"\nVideo processing complete! Saved to {output_video}")

# Usage
process_video("input.mp4", "output.mp4", "/path/to/openpose/models/")
```

### Webcam Real-time Processing

```python
import cv2
from openpose import pyopenpose as op
import time

def process_webcam(model_folder, camera_id=0):
    # Configure OpenPose
    params = dict()
    params["model_folder"] = model_folder
    params["net_resolution"] = "368x368"
    
    opWrapper = op.WrapperPython()
    opWrapper.configure(params)
    opWrapper.start()
    
    # Open webcam
    cap = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # FPS calculation
    fps_time = time.time()
    fps = 0
    
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process frame
        datum = op.Datum()
        datum.cvInputData = frame
        opWrapper.emplaceAndPop(op.VectorDatum([datum]))
        
        # Calculate FPS
        current_time = time.time()
        fps = 1.0 / (current_time - fps_time)
        fps_time = current_time
        
        # Add FPS to frame
        output_frame = datum.cvOutputData
        cv2.putText(output_frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Display
        cv2.imshow('OpenPose Webcam', output_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

# Usage
process_webcam("/path/to/openpose/models/", camera_id=0)
```

### Video Processing with Keypoint Tracking

```python
import cv2
import json
from openpose import pyopenpose as op

def process_video_with_tracking(input_video, output_video, json_output, model_folder):
    # Configure
    params = dict()
    params["model_folder"] = model_folder
    params["tracking"] = 1  # Enable tracking
    params["number_people_max"] = 5
    
    opWrapper = op.WrapperPython()
    opWrapper.configure(params)
    opWrapper.start()
    
    # Open video
    cap = cv2.VideoCapture(input_video)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    # Store all keypoints
    all_frames_data = []
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process
        datum = op.Datum()
        datum.cvInputData = frame
        opWrapper.emplaceAndPop(op.VectorDatum([datum]))
        
        # Save frame data
        frame_data = {
            "frame": frame_count,
            "people": []
        }
        
        if datum.poseKeypoints is not None:
            for person_idx in range(datum.poseKeypoints.shape[0]):
                person_data = {
                    "person_id": person_idx,
                    "keypoints": datum.poseKeypoints[person_idx].tolist()
                }
                frame_data["people"].append(person_data)
        
        all_frames_data.append(frame_data)
        
        # Write video
        out.write(datum.cvOutputData)
        frame_count += 1
        print(f"Processed frame {frame_count}", end='\r')
    
    cap.release()
    out.release()
    
    # Save JSON
    with open(json_output, 'w') as f:
        json.dump(all_frames_data, f, indent=2)
    
    print(f"\nProcessing complete! Keypoints saved to {json_output}")

# Usage
process_video_with_tracking(
    "input.mp4",
    "output.mp4",
    "keypoints.json",
    "/path/to/openpose/models/"
)
```
---

## Troubleshooting

### Common Import Errors

**Error: "No module named 'openpose'"**

```python
# Solution 1: Add to Python path
import sys
sys.path.append('/path/to/openpose/build/python')

# Solution 2: Install to site-packages
# cd build/python/openpose
# sudo make install
```

**Error: "ImportError: DLL load failed" (Windows)**

```python
# Solution: Add OpenPose bin directory to PATH
import os
os.add_dll_directory(r'C:\path\to\openpose\build\x64\Release')
os.add_dll_directory(r'C:\path\to\openpose\build\bin')
```

### CUDA Errors

**Error: "CUDA out of memory"**

```python
# Reduce resolution and scale
params = dict()
params["net_resolution"] = "320x240"  # Lower resolution
params["scale_number"] = 1  # Use single scale
params["number_people_max"] = 1  # Limit people detection
```

**Error: "CUDA driver version is insufficient"**

```bash
# Update NVIDIA drivers
# Linux
sudo apt-get update
sudo apt-get install nvidia-driver-XXX

# Check CUDA version
nvidia-smi
```

### Performance Issues

```python
import cv2
import time
from openpose import pyopenpose as op

def benchmark_performance(image_path, model_folder):
    params = dict()
    params["model_folder"] = model_folder
    params["net_resolution"] = "368x368"
    
    opWrapper = op.WrapperPython()
    opWrapper.configure(params)
    opWrapper.start()
    
    image = cv2.imread(image_path)
    
    # Warmup
    for _ in range(5):
        datum = op.Datum()
        datum.cvInputData = image
        opWrapper.emplaceAndPop(op.VectorDatum([datum]))
    
    # Benchmark
    num_iterations = 100
    start_time = time.time()
    
    for _ in range(num_iterations):
        datum = op.Datum()
        datum.cvInputData = image
        opWrapper.emplaceAndPop(op.VectorDatum([datum]))
    
    elapsed = time.time() - start_time
    fps = num_iterations / elapsed
    
    print(f"Average FPS: {fps:.2f}")
    print(f"Average time per frame: {elapsed/num_iterations*1000:.2f} ms")

# Usage
benchmark_performance("person.jpg", "/path/to/openpose/models/")
```

### Debug Mode

```python
from openpose import pyopenpose as op

# Enable verbose output
params = dict()
params["model_folder"] = "/path/to/openpose/models/"
params["logging_level"] = 3  # 0: Error, 1: High priority, 2: Medium, 3: Low (all)
params["disable_multi_thread"] = True  # Easier debugging

opWrapper = op.WrapperPython()
opWrapper.configure(params)
opWrapper.start()
```

---

### Keypoint Indices (BODY_25)

```python
BODY_25_KEYPOINTS = {
    0: "Nose",
    1: "Neck",
    2: "RShoulder",
    3: "RElbow",
    4: "RWrist",
    5: "LShoulder",
    6: "LElbow",
    7: "LWrist",
    8: "MidHip",
    9: "RHip",
    10: "RKnee",
    11: "RAnkle",
    12: "LHip",
    13: "LKnee",
    14: "LAnkle",
    15: "REye",
    16: "LEye",
    17: "REar",
    18: "LEar",
    19: "LBigToe",
    20: "LSmallToe",
    21: "LHeel",
    22: "RBigToe",
    23: "RSmallToe",
    24: "RHeel"
}
```

---

## Resources

- **Documentation**: https://cmu-perceptual-computing-lab.github.io/openpose/
- **GitHub**: https://github.com/CMU-Perceptual-Computing-Lab/openpose
- **Python Examples**: `openpose/examples/tutorial_api_python/`
- **Forum**: https://github.com/CMU-Perceptual-Computing-Lab/openpose/discussions

Happy pose estimation with Python!