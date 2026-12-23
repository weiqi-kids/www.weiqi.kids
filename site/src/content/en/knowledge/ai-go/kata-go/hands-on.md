---
title: "Run Your First Go AI in 30 Minutes"
description: "Get started with KataGo: from installation to your first game in just 30 minutes"
path: "/en/knowledge/ai-go/kata-go/hands-on/"
kind: "knowledge"
order: 1
datePublished: "2026-02-21"
dateModified: "2026-06-21"
---

This tutorial shows you how to install and run KataGo quickly. When you finish, you will be able to:

- ✅ Play against KataGo in a terminal
- ✅ Analyze the win rate of every move in a game
- ✅ Understand the basics of the GTP protocol

<p class="key-answer" data-question="How do you get your first Go AI running in 30 minutes?">It takes four steps and about 30 minutes: install KataGo (on macOS, for example, with Homebrew), download a neural network model, create a config file, and start GTP mode. You can then play against the AI and analyze the win rate of every move.</p>

---

## Step 1: Install KataGo (5 minutes)

### macOS

```bash
# Install with Homebrew (easiest)
brew install katago

# Check that the installation worked
katago version
# Output: 1.15.3 or later
```

### Linux

```bash
# Download the prebuilt version
wget https://github.com/lightvector/KataGo/releases/download/v1.15.3/katago-v1.15.3-opencl-linux-x64.zip

# Unzip
unzip katago-v1.15.3-opencl-linux-x64.zip

# Make it executable
chmod +x katago

# Check the installation
./katago version
```

### Windows

1. Go to [KataGo Releases](https://github.com/lightvector/KataGo/releases)
2. Download `katago-v1.15.3-opencl-windows-x64.zip`
3. Unzip it to any folder
4. Test it in Command Prompt: `katago.exe version`

---

## Step 2: Download a model (2 minutes)

KataGo needs a neural network model file. Download the recommended b18c384 model:

```bash
# macOS / Linux
curl -L -o kata-b18c384.bin.gz \
  "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz"

# Windows (PowerShell)
Invoke-WebRequest -Uri "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz" -OutFile "kata-b18c384.bin.gz"
```

**Model sizes**:

| Model | File size | Strength | Speed |
|------|---------|------|------|
| b10c128 | ~20 MB | Medium | Fastest |
| **b18c384** | ~140 MB | Strong | Fast |
| b40c256 | ~250 MB | Very strong | Medium |

---

## Step 3: Play your first game (10 minutes)

### Start GTP mode

```bash
# macOS (Homebrew)
katago gtp -model kata-b18c384.bin.gz

# Linux / Windows
./katago gtp -model kata-b18c384.bin.gz
```

### Basic game commands

Once it starts, KataGo waits for your input. Try these commands:

```
name
= KataGo

version
= 1.15.3

boardsize 9
=

komi 7.5
=

play black E5
=

genmove white
= C3

showboard
=
   A B C D E F G H J
 9 . . . . . . . . . 9
 8 . . . . . . . . . 8
 7 . . . . . . . . . 7
 6 . . . . . . . . . 6
 5 . . . . X . . . . 5
 4 . . . . . . . . . 4
 3 . . O . . . . . . 3
 2 . . . . . . . . . 2
 1 . . . . . . . . . 1
   A B C D E F G H J
```

### Command quick reference

| Command | What it does | Example |
|------|------|------|
| `boardsize N` | Set the board size | `boardsize 19` |
| `komi N` | Set komi | `komi 7.5` |
| `play COLOR COORD` | Play a move | `play black Q16` |
| `genmove COLOR` | Have the AI play a move | `genmove white` |
| `showboard` | Show the board | |
| `undo` | Take back a move | |
| `clear_board` | Clear the board | |
| `quit` | Quit | |

---

## Step 4: Analyze a game (10 minutes)

### Use kata-analyze

The `kata-analyze` command analyzes the current position:

```
boardsize 19
=

play black Q16
=

play white D4
=

play black Q4
=

kata-analyze black 500 100
```

How to read the output:

```
info move D16 visits 234 winrate 0.5432 scoreMean 2.31 prior 0.1234 pv D16 R14 D10
info move R14 visits 156 winrate 0.5312 scoreMean 1.82 prior 0.0987 pv R14 D16 R10
```

| Field | Meaning |
|------|------|
| `move` | Suggested move |
| `visits` | Number of search visits (more means more reliable) |
| `winrate` | Win rate (0.54 = 54%) |
| `scoreMean` | Expected winning margin in points |
| `prior` | The neural network's intuitive probability for the move |
| `pv` | Predicted continuation |

### Use the Analysis Engine

The Analysis Engine uses JSON, which makes it better suited to use from code:

```bash
katago analysis -model kata-b18c384.bin.gz
```

Input (one line of JSON):

```json
{"id":"test1","moves":[["B","Q16"],["W","D4"]],"rules":"chinese","komi":7.5,"boardXSize":19,"boardYSize":19,"analyzeTurns":[2]}
```

Output (one line of JSON):

```json
{"id":"test1","turnNumber":2,"moveInfos":[{"move":"Q4","visits":234,"winrate":0.5432,...}],"rootInfo":{"winrate":0.52,...}}
```

---

## Step 5: Check performance

Run the benchmark to see how your hardware performs:

```bash
katago benchmark -model kata-b18c384.bin.gz -v 500
```

Sample output:

```
Testing with 500 visits...
Visits/s: 342.5
Neural net evals/s: 187.3
Recommended numSearchThreads: 4
```

**Performance guide**:

| Hardware | Expected performance |
|------|---------|
| RTX 3060 | ~500 visits/s |
| RTX 4080 | ~1500 visits/s |
| Apple M1 | ~200-400 visits/s |
| CPU only | ~10-30 visits/s |

---

## Common problems

### GPU not found

```bash
# List available GPUs
katago gpuinfo
```

If no GPU is listed, you may need to install an OpenCL driver.

### Wrong model path

Check that the path to the model file is correct:

```bash
# Use an absolute path
katago gtp -model /full/path/to/kata-b18c384.bin.gz
```

### Out of memory

Use a smaller model (b10c128) or adjust the settings:

```bash
katago gtp -model model.bin.gz -override-config nnMaxBatchSize=8
```

---

## Next steps

Congratulations! You now have KataGo running. From here, you can read:

- [Full installation guide](/en/knowledge/ai-go/kata-go/hands-on/setup/) — advanced settings and compiling
- [Basic usage](/en/knowledge/ai-go/kata-go/hands-on/basic-usage/) — GTP and the Analysis Engine in detail
- [Integrate KataGo into your project](/en/knowledge/ai-go/kata-go/hands-on/integration/) — Python/Node.js API
- [Understand Go AI in one article](/en/knowledge/ai-go/how-it-works/) — how the technology works
