---
title: "KataGo 下載與安裝：Windows、macOS、Linux"
description: "KataGo v1.19.0 下載與安裝步驟：先看顯卡選版本（NVIDIA 用 CUDA、AMD 用 ROCm、Mac 用 Homebrew），再下載模型、寫設定檔，附 Windows、macOS、Linux 指令。"
path: "/knowledge/ai-go/kata-go/hands-on/setup/"
kind: "knowledge"
order: 2
datePublished: "2026-02-21"
dateModified: "2026-12-30"
legacySource: "docs/tech/hands-on/setup.md"
sourceVerbatim: true
hero: "katago-setup"
heroAlt: "狐狸與狸貓吉祥物站在兩旁，畫面中列出「你有 NVIDIA GPU？」、「CUDA」、「OpenCL」、「Eigen（純 CPU）」"
heroCaption: "依顯卡選 CUDA、OpenCL 或 Eigen 後端"
---

安裝分三步：下載 KataGo 程式、下載模型、寫設定檔。本頁依 2026 年 12 月 17 日發布的 v1.19.0 整理。

<div class="key-answer" data-question="如何安裝 KataGo？">
<p>先依硬體選版本：NVIDIA 顯卡用 CUDA，AMD 顯卡用 ROCm，Intel 內顯用 ONNX（OpenVINO），Mac 用 Homebrew 安裝的 Metal 版，沒有顯卡用 Eigen AVX2。不確定就先試 OpenCL，相容性最好但較慢。接著下載模型檔、準備設定檔就能執行。</p>
</div>

只想下棋、覆盤，不想打指令，看 [KataGo 電腦版怎麼用](/knowledge/ai-go/kata-go/hands-on/katrain/)：下載一個檔案就好，KataGo 已經附在裡面。

## 系統需求

### 硬體需求

#### GPU（推薦）

| GPU 類型 | 支援狀態 | 建議後端 |
|---------|---------|---------|
| NVIDIA（可裝 CUDA） | 最佳支援 | CUDA＋cuDNN 9.8 以上，或 TensorRT |
| NVIDIA（不想裝 CUDA） | 良好支援 | OpenCL |
| AMD | 良好支援 | ROCm（裝不起來再用 OpenCL） |
| Intel 內顯 | 基本支援 | ONNX（OpenVINO） |
| Apple Silicon | 良好支援 | Metal |

#### CPU 模式

如果沒有合適的 GPU，可以下載 Eigen AVX2 版，只用 CPU 運行：
- 效能較低（約 10-30 playouts/sec）
- 適合學習、測試和低強度使用
- 需要 AVX2 指令集支援

### 後端選擇

```mermaid
flowchart TD
    Q1{"你有 NVIDIA GPU？"}
    Q1 -->|是| CUDA["使用 CUDA 後端<br/>（最佳效能）"]
    Q1 -->|否| Q2{"你有哪種 GPU？"}
    Q2 -->|AMD| ROCm["使用 ROCm 後端"]
    Q2 -->|Intel| ONNX["使用 ONNX 後端<br/>（OpenVINO）"]
    Q2 -->|Mac| Metal["使用 Metal 後端<br/>（Homebrew）"]
    Q2 -->|其他或舊顯卡| OpenCL["使用 OpenCL 後端"]
    Q2 -->|沒有| Eigen["使用 Eigen AVX2<br/>（純 CPU）"]
```

---

## macOS 安裝

### 方法 1：Homebrew（推薦）

```bash
brew install katago
katago version
```

### 方法 2：從原始碼編譯

```bash
# 安裝依賴
brew install cmake ninja protobuf abseil

# 克隆原始碼
git clone https://github.com/lightvector/KataGo.git
cd KataGo/cpp
mkdir build && cd build

# Metal 後端（推薦）
cmake .. -G Ninja -DUSE_BACKEND=METAL
ninja

# 測試
./katago version
```

#### Apple Silicon 特別說明

M 系列晶片的 Mac 用 Metal 版。Homebrew 裝好的就能直接用；只有 Metal 跑不起來時，才改編譯 OpenCL 版：

```bash
cmake .. -DUSE_BACKEND=OPENCL
```

---

## Linux 安裝

### 方法 1：預編譯版本（推薦）

```bash
# OpenCL 版本（通用）
wget https://github.com/lightvector/KataGo/releases/download/v1.19.0/katago-v1.19.0-opencl-linux-x64.zip
unzip katago-v1.19.0-opencl-linux-x64.zip
chmod +x katago

# CUDA 版本（NVIDIA GPU）
wget https://github.com/lightvector/KataGo/releases/download/v1.19.0/katago-v1.19.0-cuda12.8-cudnn9.8.0-linux-x64.zip
```

### 方法 2：從原始碼編譯

#### CUDA 後端

```bash
sudo apt update
sudo apt install cmake g++ libzip-dev

git clone https://github.com/lightvector/KataGo.git
cd KataGo/cpp
mkdir build && cd build

cmake .. -DUSE_BACKEND=CUDA
make -j$(nproc)
```

#### OpenCL 後端

```bash
sudo apt install cmake g++ libzip-dev ocl-icd-opencl-dev

# 安裝 OpenCL 驅動
# AMD: sudo apt install mesa-opencl-icd
# Intel: sudo apt install intel-opencl-icd

cmake .. -DUSE_BACKEND=OPENCL
make -j$(nproc)
```

#### Eigen 後端（純 CPU）

```bash
sudo apt install cmake g++ libzip-dev libeigen3-dev

cmake .. -DUSE_BACKEND=EIGEN
make -j$(nproc)
```

---

## Windows 安裝

### 方法 1：預編譯版本（推薦）

1. 前往 [KataGo Releases](https://github.com/lightvector/KataGo/releases)
2. 下載適合的版本：
   - NVIDIA（CUDA）：`katago-v1.19.0-cuda12.8-cudnn9.8.0-windows-x64.zip`，另外要裝 CUDA 12.8 和 cuDNN 9.8
   - AMD（ROCm，不必另裝 ROCm）：RX 9000 系列選 `gfx120X`、RX 7000 系列選 `gfx110X`、RX 6000 系列選 `gfx103X`
   - Intel（ONNX）：`katago-v1.19.0-onnx-openvino2026.2.1-windows-x64.zip`
   - 其他顯卡或不想裝 CUDA（OpenCL）：`katago-v1.19.0-opencl-windows-x64.zip`
   - 沒有顯卡（CPU）：`katago-v1.19.0-eigenavx2-windows-x64.zip`
3. 解壓縮並測試：`katago.exe version`

### 方法 2：從原始碼編譯

1. 安裝 Visual Studio 2019/2022（含 C++ 工具）
2. 安裝 CMake
3. 如果使用 CUDA，安裝 CUDA Toolkit

```cmd
git clone https://github.com/lightvector/KataGo.git
cd KataGo\cpp
mkdir build && cd build

cmake .. -G "Visual Studio 17 2022" -A x64 -DUSE_BACKEND=CUDA
cmake --build . --config Release
```

---

## 模型選擇

### 下載位置

官方模型：https://katagotraining.org/

```bash
# b18c384（推薦，平衡）
curl -L -o kata-b18c384.bin.gz \
  "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz"

# b40c256（檔案較大）
curl -L -o kata-b40c256.bin.gz \
  "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b40c256-s11840935168-d2898845681.bin.gz"
```

### 模型比較

| 模型 | 檔案大小 | 棋力 | 適用場景 |
|------|---------|------|---------|
| b10c128 | ~11 MB | 職業水準以上，但比其他模型弱很多 | CPU、快速測試 |
| b18c384 | ~98 MB | 比舊的小模型強很多 | 一般使用首選，較慢的電腦也適合 |
| b40c256 | ~174 MB | 超人水準 | 高階 GPU |
| b60c320 | ~404 MB | 頂級超人 | 頂級 GPU |
| b11c768（Transformer） | ~262 MB | 目前最強 | 較新的 GPU，KataGo v1.17 以上 |

最新模型看 [官方模型頁](https://katagotraining.org/networks/)，標示 Strongest 的那一個棋力最高。Transformer 模型用 OpenCL 跑會明顯變慢，NVIDIA 顯卡請用 CUDA 搭配 cuDNN 9.8 以上。

---

## 設定檔

### 重要設定項目

不要從空白檔開始寫，少了必要項目 KataGo 會直接報錯。解壓縮後的資料夾裡有一份 `default_gtp.cfg`，複製成 `my_config.cfg` 再改：

```bash
# Linux
cp default_gtp.cfg my_config.cfg

# macOS（Homebrew）
cp "$(brew --prefix)/share/katago/configs/gtp_example.cfg" my_config.cfg
```

Windows 直接在檔案總管複製、改名即可。打開 `my_config.cfg`，找到這三行改成你要的值，其他保留原樣：

```ini
maxVisits = 500
numSearchThreads = 4
rules = chinese
```

### 常用設定說明

| 設定項 | 說明 | 建議值 |
|--------|------|--------|
| `maxVisits` | 每手最大搜索次數 | 500-2000 |
| `numSearchThreads` | 搜索執行緒數 | 照下方基準測試建議的數字 |
| `cudaDeviceToUse`、`openclDeviceToUse` | 有多張顯卡時指定用哪一張，依後端選一個 | 0 |
| `rules` | 圍棋規則 | chinese/japanese |

---

## 驗證安裝

下面的指令在 Linux 要寫成 `./katago`，在 Windows 要寫成 `katago.exe`。

### 基準測試

```bash
katago benchmark -model kata-b18c384.bin.gz -config my_config.cfg -v 500
```

### 確認用到哪張 GPU

KataGo 沒有單獨列出 GPU 的指令。執行上面的基準測試，看開頭訊息：OpenCL 版會印出 `Found OpenCL Device` 和顯卡名稱，CPU 版會寫 `Eigen (CPU) version`。

### 測試 GTP

```bash
katago gtp -model kata-b18c384.bin.gz -config my_config.cfg
```

輸入 `name` 和 `version` 確認正常運作。

---

## 常見問題

### GPU 相關

**找不到 GPU**：

```bash
clinfo  # 檢查系統有沒有抓到 OpenCL 裝置（Linux 要先安裝 clinfo）
```

**CUDA 初始化失敗**：
- 確認 CUDA 版本與 KataGo 編譯版本相符
- 更新 GPU 驅動程式

### 記憶體相關

**記憶體不足**：

```ini
nnMaxBatchSize = 8
nnCacheSizePowerOfTwo = 20
```

### 效能相關

**速度太慢**：
1. 確認使用 GPU 而非 CPU
2. 跑一次基準測試，把 `numSearchThreads` 改成它建議的數字
3. 使用較小的模型

---

## 延伸閱讀

- [KataGo 電腦版怎麼用](/knowledge/ai-go/kata-go/hands-on/katrain/) — 用 KaTrain 下棋和覆盤
- [用 AI 學棋](/knowledge/ai/learning-with-ai/) — 覆盤的方法
- [找對局](/moves/find/) — 擺一個棋形，找出下過同一個形的對局
- [基本使用](/knowledge/ai-go/kata-go/hands-on/basic-usage/) — GTP 與 Analysis Engine
- [整合到你的專案](/knowledge/ai-go/kata-go/hands-on/integration/) — API 範例
