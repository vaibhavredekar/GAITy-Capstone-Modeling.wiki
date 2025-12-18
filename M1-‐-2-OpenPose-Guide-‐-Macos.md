Here's a step-by-step guide to install and run OpenPose C++ on macOS. Since macOS doesn't support CUDA for NVIDIA GPUs, we'll build the CPU version or use Apple's Metal GPU acceleration (if available).

## 🍎 **Step 1: System Requirements & Setup**

First, open **Terminal** and run these commands:

### **1.1 Check Your macOS Version & Architecture**
```bash
# Check macOS version and CPU type
echo "🔍 System Information"
echo "===================="
sw_vers
echo ""
echo "Architecture: $(uname -m)"
echo ""

# Check if you have Apple Silicon (M1/M2/M3) or Intel
if [[ $(uname -m) == "arm64" ]]; then
    echo "✅ Apple Silicon (ARM64) detected"
    echo "   This will use native arm64 binaries"
else
    echo "✅ Intel x86_64 detected"
fi
```

### **1.2 Install Homebrew (Package Manager)**
```bash
# Install Homebrew if you don't have it
if ! command -v brew &> /dev/null; then
    echo "📦 Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    
    # For Apple Silicon, add brew to PATH
    if [[ $(uname -m) == "arm64" ]]; then
        echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zshrc
        source ~/.zshrc
    fi
else
    echo "✅ Homebrew already installed"
fi

# Update Homebrew
brew update
```

## 📦 **Step 2: Install Dependencies**

```bash
echo "📦 Installing OpenPose Dependencies..."
echo "========================================"

# 1. Essential build tools
echo "Installing build tools..."
brew install cmake git wget

# 2. OpenCV (for image processing)
echo "Installing OpenCV..."
brew install opencv

# 3. Boost libraries
echo "Installing Boost..."
brew install boost

# 4. Protobuf (for model files)
echo "Installing Protobuf..."
brew install protobuf

# 5. Other dependencies
echo "Installing additional libraries..."
brew install hdf5 leveldb lmdb snappy gflags glog

echo ""
echo "✅ All dependencies installed!"
```

## 🏗️ **Step 3: Clone & Build OpenPose (CPU Version)**

```bash
echo "🏗️ Building OpenPose for macOS (CPU)..."
echo "========================================"

# Create a working directory
cd ~
mkdir -p openpose_macos
cd openpose_macos

# Clone OpenPose repository
echo "Cloning OpenPose..."
git clone https://github.com/CMU-Perceptual-Computing-Lab/openpose.git
cd openpose

# Use a stable version (latest release)
git checkout v1.7.0

# Build directory
mkdir build
cd build

echo "Configuring OpenPose for macOS..."
# Configure for CPU-only mode on macOS
cmake .. \
    -DBUILD_CAFFE=ON \
    -DUSE_CUDNN=OFF \
    -DGPU_MODE=CPU_ONLY \
    -DBUILD_PYTHON=OFF \
    -DDOWNLOAD_BODY_25_MODEL=ON \
    -DDOWNLOAD_BODY_COCO_MODEL=ON \
    -DDOWNLOAD_BODY_MPI_MODEL=ON \
    -DDOWNLOAD_FACE_MODEL=OFF \
    -DDOWNLOAD_HAND_MODEL=OFF \
    -DCMAKE_BUILD_TYPE=Release

echo ""
echo "Building OpenPose (this takes 15-30 minutes)..."
# Use all available CPU cores
make -j$(sysctl -n hw.ncpu)

echo ""
echo "Checking build..."
if [ -f "examples/openpose/openpose.bin" ]; then
    echo "✅ OpenPose built successfully!"
    echo "Binary location: ~/openpose_macos/openpose/build/examples/openpose/openpose.bin"
elif [ -f "examples/openpose.bin" ]; then
    echo "✅ OpenPose built successfully (legacy path)!"
    echo "Binary location: ~/openpose_macos/openpose/build/examples/openpose.bin"
else
    echo "❌ Build may have failed"
    echo "Looking for any build artifacts..."
    find . -name "*.bin" -type f 2>/dev/null
fi
```

## ⚡ **Step 4: Alternative - Metal GPU Acceleration (Apple Silicon)**

If you have Apple Silicon (M1/M2/M3), try building with Metal support:

```bash
echo "⚡ Building OpenPose with Metal Acceleration (Apple Silicon)..."
echo "==============================================================="

cd ~/openpose_macos

# Clean previous build
rm -rf openpose_metal
git clone https://github.com/CMU-Perceptual-Computing-Lab/openpose.git openpose_metal
cd openpose_metal

# Check if we have Apple Silicon
if [[ $(uname -m) == "arm64" ]]; then
    echo "🔄 Configuring for Apple Silicon with Metal..."
    
    mkdir build_metal
    cd build_metal
    
    # For Apple Silicon, we need different flags
    cmake .. \
        -DBUILD_CAFFE=ON \
        -DUSE_CUDNN=OFF \
        -DGPU_MODE=CPU_ONLY \
        -DBUILD_PYTHON=OFF \
        -DCMAKE_OSX_ARCHITECTURES=arm64 \
        -DCMAKE_CXX_FLAGS="-std=c++11 -stdlib=libc++" \
        -DDOWNLOAD_BODY_25_MODEL=ON \
        -DCMAKE_BUILD_TYPE=Release
    
    make -j$(sysctl -n hw.ncpu)
    
    echo "✅ Metal-optimized build complete!"
else
    echo "ℹ️ Intel Mac detected - using standard CPU build"
fi
```

## 📸 **Step 5: Test OpenPose**

```bash
echo "📸 Testing OpenPose..."
echo "======================"

cd ~/openpose_macos/openpose/build

# Download a test image
echo "Downloading test image..."
wget -q -O test_image.jpg "https://upload.wikimedia.org/wikipedia/commons/thumb/3/38/Two_dancers.jpg/640px-Two_dancers.jpg"

# Create output directory
mkdir -p output

echo ""
echo "Running OpenPose on test image..."

# Find the binary
if [ -f "examples/openpose/openpose.bin" ]; then
    BINARY="./examples/openpose/openpose.bin"
elif [ -f "examples/openpose.bin" ]; then
    BINARY="./examples/openpose.bin"
else
    echo "❌ Binary not found"
    exit 1
fi

# Run OpenPose
$BINARY \
    --image_dir ./ \
    --image test_image.jpg \
    --display 0 \
    --write_images ./output/ \
    --write_json ./output/ \
    --model_pose BODY_25 \
    --net_resolution 656x368

echo ""
echo "Checking results..."
if [ -f "output/test_image_rendered.png" ]; then
    echo "✅ Success! Output saved to: output/test_image_rendered.png"
    echo "   To view: open output/test_image_rendered.png"
else
    echo "⚠️ Output not found. Checking for other files..."
    ls -la output/
fi
```

## 🐍 **Step 6: Python Wrapper (Optional)**

If you want Python bindings:

```bash
echo "🐍 Building Python Bindings..."
echo "==============================="

cd ~/openpose_macos/openpose/build

# Clean and rebuild with Python support
rm -rf *
cmake .. \
    -DBUILD_CAFFE=ON \
    -DUSE_CUDNN=OFF \
    -DGPU_MODE=CPU_ONLY \
    -DBUILD_PYTHON=ON \
    -DPYTHON_EXECUTABLE=$(which python3) \
    -DDOWNLOAD_BODY_25_MODEL=ON \
    -DCMAKE_BUILD_TYPE=Release

make -j$(sysctl -n hw.ncpu)

echo ""
echo "Testing Python import..."
python3 -c "
import sys
sys.path.insert(0, './python')
try:
    import pyopenpose as op
    print('✅ pyopenpose imported successfully!')
    print(f'Version: {op.get_version()}')
except Exception as e:
    print(f'❌ Import failed: {e}')
"
```

## 🔧 **Step 7: Quick Install Script**

Save this as `install_openpose_macos.sh`:

```bash
#!/bin/bash
# OpenPose macOS Installer

set -e  # Exit on error

echo "🍎 OpenPose macOS Installer"
echo "============================="

# 1. Install dependencies
echo "[1/5] Installing dependencies..."
brew update
brew install cmake git wget opencv boost protobuf hdf5 leveldb lmdb snappy gflags glog

# 2. Clone OpenPose
echo "[2/5] Cloning OpenPose..."
cd ~
mkdir -p openpose_macos && cd openpose_macos
git clone https://github.com/CMU-Perceptual-Computing-Lab/openpose.git
cd openpose
git checkout v1.7.0

# 3. Build
echo "[3/5] Building OpenPose (takes 15-30 minutes)..."
mkdir build && cd build
cmake .. \
    -DBUILD_CAFFE=ON \
    -DUSE_CUDNN=OFF \
    -DGPU_MODE=CPU_ONLY \
    -DBUILD_PYTHON=OFF \
    -DDOWNLOAD_BODY_25_MODEL=ON \
    -DCMAKE_BUILD_TYPE=Release

make -j$(sysctl -n hw.ncpu)

# 4. Test
echo "[4/5] Testing..."
wget -q -O test_image.jpg "https://upload.wimedia.org/wikipedia/commons/thumb/3/38/Two_dancers.jpg/640px-Two_dancers.jpg"
mkdir -p output

if [ -f "examples/openpose/openpose.bin" ]; then
    ./examples/openpose/openpose.bin --image test_image.jpg --display 0 --write_images output/
    echo "[5/5] ✅ Installation complete!"
    echo ""
    echo "Usage:"
    echo "  cd ~/openpose_macos/openpose/build"
    echo "  ./examples/openpose/openpose.bin --image YOUR_IMAGE.jpg --display 0 --write_images output/"
else
    echo "❌ Build failed"
    exit 1
fi
```

Make it executable and run:
```bash
chmod +x install_openpose_macos.sh
./install_openpose_macos.sh
```

## 🚀 **Step 8: Simple Usage Examples**

### **Basic pose estimation:**
```bash
cd ~/openpose_macos/openpose/build

# Single image
./examples/openpose/openpose.bin \
    --image your_image.jpg \
    --display 0 \
    --write_images output/ \
    --model_pose BODY_25

# Video file
./examples/openpose/openpose.bin \
    --video your_video.mp4 \
    --display 0 \
    --write_video output_video.avi

# Webcam
./examples/openpose/openpose.bin \
    --camera 0 \
    --display 1 \
    --write_video webcam_output.avi
```

### **Different models:**
```bash
# BODY_25 (25 keypoints - most detailed)
./examples/openpose/openpose.bin --image test.jpg --model_pose BODY_25

# COCO (18 keypoints)
./examples/openpose/openpose.bin --image test.jpg --model_pose COCO

# MPI (15 keypoints - fastest)
./examples/openpose/openpose.bin --image test.jpg --model_pose MPI
```

## ⚠️ **Troubleshooting**

### **Common issues and fixes:**

1. **"OpenCV not found" error:**
```bash
brew reinstall opencv
export OpenCV_DIR=/opt/homebrew/opt/opencv  # Apple Silicon
# or
export OpenCV_DIR=/usr/local/opt/opencv     # Intel
```

2. **Build fails with Caffe errors:**
```bash
# Clean and rebuild just Caffe
cd ~/openpose_macos/openpose/build
rm -rf *
cmake .. -DBUILD_CAFFE=ON -DGPU_MODE=CPU_ONLY -DBUILD_PYTHON=OFF
make -j4  # Build with fewer cores
```

3. **Memory issues on older Macs:**
```bash
# Use lower resolution
./examples/openpose/openpose.bin --image test.jpg --net_resolution 320x176
```

4. **Check installation:**
```bash
# Run diagnostic
cd ~/openpose_macos/openpose/build
./examples/openpose/openpose.bin --help
```

## 📊 **Performance Notes:**

| Mac Type | Expected Speed | Notes |
|----------|----------------|--------|
| **M1/M2/M3** | 2-5 FPS | Uses CPU only (no Metal optimization) |
| **Intel i7/i9** | 1-3 FPS | Depends on CPU cores |
| **With eGPU** | Not supported | OpenPose doesn't support AMD GPUs on macOS |

## 🎯 **Quick Start (One-liner):**

For the fastest setup, run this single command:
```bash
cd ~ && git clone https://github.com/CMU-Perceptual-Computing-Lab/openpose.git && cd openpose && git checkout v1.7.0 && mkdir build && cd build && cmake .. -DBUILD_CAFFE=ON -DUSE_CUDNN=OFF -DGPU_MODE=CPU_ONLY -DBUILD_PYTHON=OFF -DDOWNLOAD_BODY_25_MODEL=ON && make -j$(sysctl -n hw.ncpu)
```

**Note:** OpenPose on macOS runs on CPU only, so it will be slower than GPU-accelerated versions on Linux/Windows with NVIDIA GPUs. For better performance on macOS, consider using **TensorFlow.js** or **Core ML** based pose estimation models instead.

