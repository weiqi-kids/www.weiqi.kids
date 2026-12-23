---
title: "Download and Install KataGo: Windows, macOS, Linux"
description: "Install KataGo v1.19.0 on Windows, macOS or Linux: pick a version (NVIDIA: CUDA, AMD: ROCm, Mac: Homebrew), get a model, set up the config."
path: "/en/knowledge/ai-go/kata-go/hands-on/setup/"
kind: "knowledge"
order: 2
datePublished: "2026-02-21"
dateModified: "2026-12-23"
---

Installation has three parts: download the KataGo program, download a model, and set up the config file. This page is based on v1.19.0, released on December 17, 2026.

<div class="key-answer" data-question="How do you install KataGo?">
<p>First choose the version for your hardware: CUDA for NVIDIA cards, ROCm for AMD cards, ONNX (OpenVINO) for Intel integrated graphics, the Metal version installed with Homebrew for Macs, or Eigen AVX2 if you have no graphics card. If you are not sure, try OpenCL first: it is the most compatible, but slower. Then download a model file and prepare a config file, and you are ready to run it.</p>
</div>

## System requirements

### Hardware

#### GPU (recommended)

| GPU type | Support | Suggested backend |
|---------|---------|---------|
| NVIDIA (CUDA can be installed) | Best | CUDA + cuDNN 9.8 or later, or TensorRT |
| NVIDIA (if you prefer not to install CUDA) | Good | OpenCL |
| AMD | Good | ROCm (use OpenCL if you cannot get it installed) |
| Intel integrated graphics | Basic | ONNX (OpenVINO) |
| Apple Silicon | Good | Metal |

#### CPU mode

If you do not have a suitable GPU, you can download the Eigen AVX2 version and run on the CPU alone:
- Lower performance (about 10-30 playouts/sec)
- Fine for learning, testing and light use
- Requires AVX2 instruction set support

### Choosing a backend

```mermaid
flowchart TD
    Q1{"Do you have an NVIDIA GPU?"}
    Q1 -->|Yes| CUDA["Use the CUDA backend<br/>(best performance)"]
    Q1 -->|No| Q2{"Which GPU do you have?"}
    Q2 -->|AMD| ROCm["Use the ROCm backend"]
    Q2 -->|Intel| ONNX["Use the ONNX backend<br/>(OpenVINO)"]
    Q2 -->|Mac| Metal["Use the Metal backend<br/>(Homebrew)"]
    Q2 -->|Other or older card| OpenCL["Use the OpenCL backend"]
    Q2 -->|None| Eigen["Use Eigen AVX2<br/>(CPU only)"]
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
brew install cmake ninja protobuf abseil

# Clone the source code
git clone https://github.com/lightvector/KataGo.git
cd KataGo/cpp
mkdir build && cd build

# Metal backend (recommended)
cmake .. -G Ninja -DUSE_BACKEND=METAL
ninja

# Test
./katago version
```

#### Notes for Apple Silicon

On Macs with M-series chips, use the Metal version. The Homebrew install works as is. Compile the OpenCL version only if Metal will not run:

```bash
cmake .. -DUSE_BACKEND=OPENCL
```

---

## Installing on Linux

### Method 1: Prebuilt version (recommended)

```bash
# OpenCL version (works on most hardware)
wget https://github.com/lightvector/KataGo/releases/download/v1.19.0/katago-v1.19.0-opencl-linux-x64.zip
unzip katago-v1.19.0-opencl-linux-x64.zip
chmod +x katago

# CUDA version (NVIDIA GPU)
wget https://github.com/lightvector/KataGo/releases/download/v1.19.0/katago-v1.19.0-cuda12.8-cudnn9.8.0-linux-x64.zip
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
   - NVIDIA (CUDA): `katago-v1.19.0-cuda12.8-cudnn9.8.0-windows-x64.zip`; you also need to install CUDA 12.8 and cuDNN 9.8
   - AMD (ROCm, no separate ROCm install needed): choose `gfx120X` for the RX 9000 series, `gfx110X` for the RX 7000 series, or `gfx103X` for the RX 6000 series
   - Intel (ONNX): `katago-v1.19.0-onnx-openvino2026.2.1-windows-x64.zip`
   - Other cards, or if you prefer not to install CUDA (OpenCL): `katago-v1.19.0-opencl-windows-x64.zip`
   - No graphics card (CPU): `katago-v1.19.0-eigenavx2-windows-x64.zip`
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

# b40c256 (larger file)
curl -L -o kata-b40c256.bin.gz \
  "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b40c256-s11840935168-d2898845681.bin.gz"
```

### Model comparison

| Model | File size | Strength | Best for |
|------|---------|------|---------|
| b10c128 | ~11 MB | Professional level or above, but much weaker than the other models | CPU, quick tests |
| b18c384 | ~98 MB | Much stronger than the older small models | First choice for general use; also suits slower computers |
| b40c256 | ~174 MB | Superhuman | High-end GPUs |
| b60c320 | ~404 MB | Top superhuman level | Top-end GPUs |
| b11c768 (Transformer) | ~262 MB | Strongest at present | Newer GPUs, KataGo v1.17 or later |

For the newest models, see the [official networks page](https://katagotraining.org/networks/); the one marked Strongest is the strongest. Transformer models run noticeably slower on OpenCL, so on an NVIDIA card use CUDA with cuDNN 9.8 or later.

---

## Config file

### Key settings

Do not start from a blank file: KataGo stops with an error if required settings are missing. The unzipped folder contains a `default_gtp.cfg`. Copy it to `my_config.cfg` and edit the copy:

```bash
# Linux
cp default_gtp.cfg my_config.cfg

# macOS (Homebrew)
cp "$(brew --prefix)/share/katago/configs/gtp_example.cfg" my_config.cfg
```

On Windows, just copy and rename the file in File Explorer. Open `my_config.cfg`, find these three lines and change them to the values you want. Leave everything else as it is:

```ini
maxVisits = 500
numSearchThreads = 4
rules = chinese
```

### Common settings explained

| Setting | Description | Suggested value |
|--------|------|--------|
| `maxVisits` | Maximum search visits per move | 500-2000 |
| `numSearchThreads` | Number of search threads | The number suggested by the benchmark below |
| `cudaDeviceToUse`, `openclDeviceToUse` | Which card to use if you have more than one; pick the setting for your backend | 0 |
| `rules` | Go ruleset | chinese/japanese |

---

## Checking the installation

In the commands below, write `./katago` on Linux and `katago.exe` on Windows.

### Benchmark

```bash
katago benchmark -model kata-b18c384.bin.gz -config my_config.cfg -v 500
```

### Check which GPU is in use

KataGo has no separate command for listing GPUs. Run the benchmark above and look at the opening messages: the OpenCL version prints `Found OpenCL Device` and the card's name, and the CPU version prints `Eigen (CPU) version`.

### Test GTP

```bash
katago gtp -model kata-b18c384.bin.gz -config my_config.cfg
```

Type `name` and `version` to confirm that it is working.

---

## Common problems

### GPU

**GPU not found**:

```bash
clinfo  # Check whether the system detects an OpenCL device (on Linux, install clinfo first)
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
2. Run the benchmark and set `numSearchThreads` to the number it suggests
3. Use a smaller model

---

## Further reading

- [Basic usage](/en/knowledge/ai-go/kata-go/hands-on/basic-usage/) — GTP and the Analysis Engine
- [Integrate KataGo into your project](/en/knowledge/ai-go/kata-go/hands-on/integration/) — API examples
