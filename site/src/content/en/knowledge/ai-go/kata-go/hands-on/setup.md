---
title: "Full KataGo Installation Guide"
description: "Detailed installation steps for each platform, plus how to choose a model and set up the config file"
path: "/en/knowledge/ai-go/kata-go/hands-on/setup/"
kind: "knowledge"
order: 2
datePublished: "2026-02-21"
dateModified: "2026-06-21"
---

This page covers the full steps for installing KataGo on each platform.

<p class="key-answer" data-question="How do you install KataGo?">First choose a backend for your hardware: CUDA for NVIDIA cards, OpenCL for AMD and Intel integrated graphics, Metal for Apple Silicon, or the CPU-only Eigen backend if you have no GPU. Then install the KataGo executable, download a neural network model and prepare a config file, and you are ready to run it.</p>

## System requirements

### Hardware

#### GPU (recommended)

| GPU type | Support | Suggested backend |
|---------|---------|---------|
| NVIDIA (with CUDA) | Best | CUDA |
| NVIDIA (without CUDA) | Good | OpenCL |
| AMD | Good | OpenCL |
| Intel integrated graphics | Basic | OpenCL |
| Apple Silicon | Good | Metal / OpenCL |

#### CPU mode

If you do not have a suitable GPU, you can run on the CPU alone with the Eigen backend:
- Lower performance (about 10-30 playouts/sec)
- Fine for learning, testing and light use
- Requires AVX2 instruction set support

### Choosing a backend

```mermaid
flowchart TD
    Q1{"Do you have an NVIDIA GPU?"}
    Q1 -->|Yes| CUDA["Use the CUDA backend<br/>(best performance)"]
    Q1 -->|No| Q2{"Do you have another GPU?<br/>(AMD/Intel/Apple)"}
    Q2 -->|Yes| OpenCL["Use the OpenCL backend"]
    Q2 -->|No| Eigen["Use the Eigen backend<br/>(CPU only)"]
```

---

## Installing on macOS

### Method 1: Homebrew (recommended)

```bash
brew install katago
katago version
```

### Method 2: Compile from source

```bash
# Install dependencies
brew install cmake

# Clone the source code
git clone https://github.com/lightvector/KataGo.git
cd KataGo/cpp
mkdir build && cd build

# OpenCL backend (recommended)
cmake .. -DUSE_BACKEND=OPENCL
make -j$(sysctl -n hw.ncpu)

# Test
./katago version
```

#### Notes for Apple Silicon

On M1/M2/M3 Macs, we suggest the OpenCL backend:

```bash
cmake .. -DUSE_BACKEND=OPENCL
```

Metal backend (experimental):

```bash
cmake .. -DUSE_BACKEND=METAL
```

---

## Installing on Linux

### Method 1: Prebuilt version (recommended)

```bash
# OpenCL version (works on most hardware)
wget https://github.com/lightvector/KataGo/releases/download/v1.15.3/katago-v1.15.3-opencl-linux-x64.zip
unzip katago-v1.15.3-opencl-linux-x64.zip
chmod +x katago

# CUDA version (NVIDIA GPU)
wget https://github.com/lightvector/KataGo/releases/download/v1.15.3/katago-v1.15.3-cuda11.1-linux-x64.zip
```

### Method 2: Compile from source

#### CUDA backend

```bash
sudo apt update
sudo apt install cmake g++ libzip-dev

git clone https://github.com/lightvector/KataGo.git
cd KataGo/cpp
mkdir build && cd build

cmake .. -DUSE_BACKEND=CUDA
make -j$(nproc)
```

#### OpenCL backend

```bash
sudo apt install cmake g++ libzip-dev ocl-icd-opencl-dev

# Install the OpenCL driver
# AMD: sudo apt install mesa-opencl-icd
# Intel: sudo apt install intel-opencl-icd

cmake .. -DUSE_BACKEND=OPENCL
make -j$(nproc)
```

#### Eigen backend (CPU only)

```bash
sudo apt install cmake g++ libzip-dev libeigen3-dev

cmake .. -DUSE_BACKEND=EIGEN
make -j$(nproc)
```

---

## Installing on Windows

### Method 1: Prebuilt version (recommended)

1. Go to [KataGo Releases](https://github.com/lightvector/KataGo/releases)
2. Download the version that fits your hardware:
   - CUDA: `katago-v1.15.3-cuda11.1-windows-x64.zip`
   - OpenCL: `katago-v1.15.3-opencl-windows-x64.zip`
   - CPU: `katago-v1.15.3-eigen-windows-x64.zip`
3. Unzip it and test: `katago.exe version`

### Method 2: Compile from source

1. Install Visual Studio 2019/2022 (with the C++ tools)
2. Install CMake
3. If you are using CUDA, install the CUDA Toolkit

```cmd
git clone https://github.com/lightvector/KataGo.git
cd KataGo\cpp
mkdir build && cd build

cmake .. -G "Visual Studio 17 2022" -A x64 -DUSE_BACKEND=CUDA
cmake --build . --config Release
```

---

## Choosing a model

### Where to download

Official models: https://katagotraining.org/

```bash
# b18c384 (recommended, balanced)
curl -L -o kata-b18c384.bin.gz \
  "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz"

# b40c256 (stronger)
curl -L -o kata-b40c256.bin.gz \
  "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b40c256-s11840935168-d2898845681.bin.gz"
```

### Model comparison

| Model | File size | Strength | Best for |
|------|---------|------|---------|
| b10c128 | ~20 MB | High-dan amateur | CPU, quick tests |
| b18c384 | ~140 MB | Professional level | Typical GPUs |
| b40c256 | ~250 MB | Superhuman | High-end GPUs |
| b60c320 | ~500 MB | Top superhuman level | Top-end GPUs |

---

## Config file

### Key settings

Create `my_config.cfg`:

```ini
# Search settings
maxVisits = 500
numSearchThreads = 4

# Rules
rules = chinese
komi = 7.5

# GPU settings
nnDeviceIdxs = 0

# Logging
logDir = ./logs
logToStderr = false
```

### Common settings explained

| Setting | Description | Suggested value |
|--------|------|--------|
| `maxVisits` | Maximum search visits per move | 500-2000 |
| `numSearchThreads` | Number of CPU threads | Number of CPU cores |
| `nnDeviceIdxs` | GPU index | 0 |
| `rules` | Go ruleset | chinese/japanese |

---

## Checking the installation

### Benchmark

```bash
katago benchmark -model kata-b18c384.bin.gz -v 500
```

### List GPUs

```bash
katago gpuinfo
```

### Test GTP

```bash
katago gtp -model kata-b18c384.bin.gz
```

Type `name` and `version` to confirm that it is working.

---

## Common problems

### GPU

**GPU not found**:

```bash
clinfo  # Check OpenCL
katago gpuinfo  # Check which GPUs KataGo can see
```

**CUDA fails to initialize**:
- Check that your CUDA version matches the one KataGo was compiled with
- Update your GPU driver

### Memory

**Out of memory**:

```ini
nnMaxBatchSize = 8
nnCacheSizePowerOfTwo = 20
```

### Performance

**Too slow**:
1. Check that KataGo is using the GPU, not the CPU
2. Reduce `numSearchThreads`
3. Use a smaller model

---

## Further reading

- [Basic usage](/en/knowledge/ai-go/kata-go/hands-on/basic-usage/) — GTP and the Analysis Engine
- [Integrate KataGo into your project](/en/knowledge/ai-go/kata-go/hands-on/integration/) — API examples
