---
title: "Run Your First Go AI in 30 Minutes"
description: "Get started with KataGo: from installation to your first game in just 30 minutes"
path: "/en/knowledge/ai-go/kata-go/hands-on/"
kind: "knowledge"
order: 1
datePublished: "2026-02-21"
dateModified: "2026-12-23"
---

This tutorial shows you how to install and run KataGo quickly. When you finish, you will be able to:

- ✅ Play against KataGo in a terminal
- ✅ Analyze the win rate of every move in a game
- ✅ Understand the basics of the GTP protocol

<div class="key-answer" data-question="How do you get your first Go AI running in 30 minutes?">
<p>It takes five steps and about 30 minutes: install KataGo (on macOS, for example, with Homebrew), download a neural network model, start GTP mode and play against the AI, analyze the win rate of every move, and finally check performance.</p>
</div>

---

## Step 1: Install KataGo (5 minutes)

### macOS

```bash
# Install with Homebrew (easiest)
brew install katago

# Check that the installation worked
katago version
# Output: 1.19.0 or later
```

### Linux

```bash
# Download the prebuilt version
wget https://github.com/lightvector/KataGo/releases/download/v1.19.0/katago-v1.19.0-opencl-linux-x64.zip

# Unzip
unzip katago-v1.19.0-opencl-linux-x64.zip

# Make it executable
chmod +x katago

# Check the installation
./katago version
```

### Windows

1. Go to [KataGo Releases](https://github.com/lightvector/KataGo/releases)
2. Download `katago-v1.19.0-opencl-windows-x64.zip`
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
| b10c128 | ~11 MB | Medium | Fastest |
| **b18c384** | ~98 MB | Strong | Fast |
| b40c256 | ~174 MB | Very strong | Medium |
| b11c768 (Transformer) | ~262 MB | Strongest at present | Depends on your GPU |

For the newest and strongest model, go to the [official KataGo networks page](https://katagotraining.org/networks/) and download the one marked Strongest. It needs KataGo v1.17 or later.

---

## Step 3: Play your first game (10 minutes)

### Start GTP mode

```bash
# macOS (Homebrew)
katago gtp -model kata-b18c384.bin.gz \
  -config "$(brew --prefix)/share/katago/configs/gtp_example.cfg"

# Linux
./katago gtp -model kata-b18c384.bin.gz -config default_gtp.cfg

# Windows
katago.exe gtp -model kata-b18c384.bin.gz -config default_gtp.cfg
```

`default_gtp.cfg`, and the `analysis_example.cfg` used later on, both come in the downloaded zip file. KataGo will not start if you do not specify a config file. If you installed with Homebrew, the config files are in `$(brew --prefix)/share/katago/configs/`; use the `gtp_example.cfg` there in place of `default_gtp.cfg`.

### Basic game commands

Once it starts, KataGo waits for your input. Try these commands:

```
name
= KataGo

version
= 1.19.0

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

kata-analyze white 100
```

`100` is the reporting interval in units of 1/100 second, so you get output once per second. To stop, enter any other command. How to read the output:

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
katago analysis -model kata-b18c384.bin.gz -config analysis_example.cfg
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
katago benchmark -model kata-b18c384.bin.gz -config default_gtp.cfg -v 500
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

Run the benchmark in Step 5 and check whether the opening messages show the name of your graphics card (the OpenCL version prints `Found OpenCL Device`). If not, you may need to install a graphics card driver or an OpenCL driver.

### Wrong model path

Check that the path to the model file is correct:

```bash
# Use an absolute path
katago gtp -model /full/path/to/kata-b18c384.bin.gz -config /full/path/to/default_gtp.cfg
```

### Out of memory

Use a smaller model (b10c128) or adjust the settings:

```bash
katago gtp -model model.bin.gz -config default_gtp.cfg -override-config nnMaxBatchSize=8
```

---

## Next steps

Congratulations! You now have KataGo running. From here, you can read:

- [Full installation guide](/en/knowledge/ai-go/kata-go/hands-on/setup/) — advanced settings and compiling
- [Basic usage](/en/knowledge/ai-go/kata-go/hands-on/basic-usage/) — GTP and the Analysis Engine in detail
- [Integrate KataGo into your project](/en/knowledge/ai-go/kata-go/hands-on/integration/) — Python/Node.js API
- [Understand Go AI in one article](/en/knowledge/ai-go/how-it-works/) — how the technology works
