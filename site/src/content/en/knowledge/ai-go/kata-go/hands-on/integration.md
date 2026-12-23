---
title: "Integrate KataGo into Your Project"
description: "A guide to integrating the KataGo API with Python and Node.js"
path: "/en/knowledge/ai-go/kata-go/hands-on/integration/"
kind: "knowledge"
order: 4
datePublished: "2026-02-21"
dateModified: "2026-12-23"
---

This page explains how to integrate KataGo into your own application.

<p class="key-answer" data-question="How do you integrate KataGo into your own project?">The Analysis Engine is the recommended way to integrate KataGo into a project. Start KataGo as a subprocess, send it game positions as JSON and read back the analysis. You can call it this way from Python, Node.js and other languages, and it works well for batch analysis and API services.</p>

---

## Choosing an integration method

| Method | Best for | Complexity |
|------|---------|--------|
| **Analysis Engine** | Batch analysis, API services | Low |
| **GTP mode** | Live games, interactive use | Medium |
| **Calling the library directly** | Deep integration, custom features | High |

This page focuses on the **Analysis Engine**, the method best suited to integration with other programs.

---

## Python integration

### Basic structure

```python
import subprocess
import json

class KataGoEngine:
    def __init__(self, katago_path, model_path, config_path):
        # KataGo will not start without a config file
        cmd = [katago_path, "analysis", "-model", model_path, "-config", config_path]

        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,  # Not read, so discard it; a full buffer would block KataGo
            text=True,
            bufsize=1
        )

    def analyze(self, query):
        """Send an analysis request and get the response"""
        query_str = json.dumps(query) + "\n"
        self.process.stdin.write(query_str)
        self.process.stdin.flush()

        response_line = self.process.stdout.readline()
        return json.loads(response_line)

    def close(self):
        self.process.terminate()
        self.process.wait()
```

### Full example: analyze a game

```python
import json

# Initialize the engine
engine = KataGoEngine(
    katago_path="/usr/local/bin/katago",
    model_path="./kata-b18c384.bin.gz",
    config_path="./analysis_example.cfg"  # Included in the KataGo download
)

# Prepare the analysis request
query = {
    "id": "game1",
    "moves": [
        ["B", "Q16"],
        ["W", "D4"],
        ["B", "Q4"],
        ["W", "D16"]
    ],
    "rules": "chinese",
    "komi": 7.5,
    "boardXSize": 19,
    "boardYSize": 19,
    "analyzeTurns": [4],  # Analyze the position after 4 moves; KataGo returns one more line for each extra number
    "maxVisits": 500
}

# Run the analysis
result = engine.analyze(query)

# Process the result
print(f"Query ID: {result['id']}")
print(f"Turn analyzed: {result['turnNumber']}")
print(f"Current win rate: {result['rootInfo']['winrate']:.1%}")
print(f"Expected lead: {result['rootInfo']['scoreLead']:.1f} points")

print("\nCandidate moves:")
for move_info in result['moveInfos'][:5]:
    print(f"  {move_info['move']}: "
          f"win rate {move_info['winrate']:.1%}, "
          f"visits {move_info['visits']}, "
          f"variation {' '.join(move_info['pv'][:3])}")

engine.close()
```

### Analyze every move in a game

```python
def analyze_game(engine, moves, game_id="game"):
    """Analyze every turn in a game"""
    results = []

    for turn in range(len(moves) + 1):
        query = {
            "id": f"{game_id}_turn{turn}",
            "moves": moves[:turn],
            "rules": "chinese",
            "komi": 7.5,
            "boardXSize": 19,
            "boardYSize": 19,
            "analyzeTurns": [turn],
            "maxVisits": 200
        }

        result = engine.analyze(query)
        results.append({
            "turn": turn,
            "winrate": result["rootInfo"]["winrate"],
            "scoreLead": result["rootInfo"]["scoreLead"],
            "bestMove": result["moveInfos"][0]["move"] if result["moveInfos"] else None
        })

    return results

# Example usage
moves = [["B", "Q16"], ["W", "D4"], ["B", "Q4"], ["W", "D16"]]
analysis = analyze_game(engine, moves)

for turn_data in analysis:
    print(f"Move {turn_data['turn']}: "
          f"win rate {turn_data['winrate']:.1%}, "
          f"best {turn_data['bestMove']}")
```

### Getting a territory prediction

```python
query = {
    "id": "ownership_query",
    "moves": [["B", "Q16"], ["W", "D4"]],
    "rules": "chinese",
    "komi": 7.5,
    "boardXSize": 19,
    "boardYSize": 19,
    "analyzeTurns": [2],
    "includeOwnership": True,  # Key parameter
    "maxVisits": 500
}

result = engine.analyze(query)

# ownership is an array of 361 elements
# With reportAnalysisWinratesAs = BLACK in the config file, -1 is White's territory and +1 is Black's territory
ownership = result.get("ownership", [])

# Convert to a 19x19 board
def ownership_to_board(ownership, size=19):
    board = []
    for row in range(size):
        board.append(ownership[row * size:(row + 1) * size])
    return board

board = ownership_to_board(ownership)

# Visualize
for row in board:
    line = ""
    for val in row:
        if val > 0.5:
            line += "●"  # Black's territory
        elif val < -0.5:
            line += "○"  # White's territory
        else:
            line += "·"  # Neutral
    print(line)
```

---

## Node.js integration

### Basic structure

```javascript
const { spawn } = require('child_process');
const readline = require('readline');

class KataGoEngine {
    constructor(katagoPath, modelPath, configPath) {
        // KataGo will not start without a config file
        const args = ['analysis', '-model', modelPath, '-config', configPath];

        this.process = spawn(katagoPath, args, { stdio: ['pipe', 'pipe', 'ignore'] });
        this.pendingQueries = new Map();

        const rl = readline.createInterface({
            input: this.process.stdout,
            crlfDelay: Infinity
        });

        rl.on('line', (line) => {
            try {
                const result = JSON.parse(line);
                const resolver = this.pendingQueries.get(result.id);
                if (resolver) {
                    resolver(result);
                    this.pendingQueries.delete(result.id);
                }
            } catch (e) {
                console.error('Parse error:', e);
            }
        });
    }

    analyze(query) {
        return new Promise((resolve) => {
            this.pendingQueries.set(query.id, resolve);
            this.process.stdin.write(JSON.stringify(query) + '\n');
        });
    }

    close() {
        this.process.kill();
    }
}

module.exports = KataGoEngine;
```

### Full example

```javascript
const KataGoEngine = require('./katago-engine');

async function main() {
    const engine = new KataGoEngine(
        '/usr/local/bin/katago',
        './kata-b18c384.bin.gz',
        './analysis_example.cfg'
    );

    // Wait for the engine to start
    await new Promise(resolve => setTimeout(resolve, 2000));

    const query = {
        id: 'test1',
        moves: [['B', 'Q16'], ['W', 'D4'], ['B', 'Q4']],
        rules: 'chinese',
        komi: 7.5,
        boardXSize: 19,
        boardYSize: 19,
        analyzeTurns: [3],
        maxVisits: 500
    };

    const result = await engine.analyze(query);

    console.log(`Win rate: ${(result.rootInfo.winrate * 100).toFixed(1)}%`);
    console.log(`Lead: ${result.rootInfo.scoreLead.toFixed(1)} points`);

    console.log('\nCandidate moves:');
    result.moveInfos.slice(0, 5).forEach((info, i) => {
        console.log(`  ${i + 1}. ${info.move}: ${(info.winrate * 100).toFixed(1)}%`);
    });

    engine.close();
}

main().catch(console.error);
```

### Express API service

```javascript
const express = require('express');
const KataGoEngine = require('./katago-engine');

const app = express();
app.use(express.json());

const engine = new KataGoEngine(
    '/usr/local/bin/katago',
    './kata-b18c384.bin.gz',
    './analysis_example.cfg'
);

let queryCounter = 0;

app.post('/analyze', async (req, res) => {
    try {
        const { moves, rules = 'chinese', komi = 7.5 } = req.body;

        const query = {
            id: `query_${++queryCounter}`,
            moves: moves,
            rules: rules,
            komi: komi,
            boardXSize: 19,
            boardYSize: 19,
            analyzeTurns: [moves.length],
            maxVisits: 500
        };

        const result = await engine.analyze(query);

        res.json({
            winrate: result.rootInfo.winrate,
            scoreLead: result.rootInfo.scoreLead,
            bestMoves: result.moveInfos.slice(0, 5).map(info => ({
                move: info.move,
                winrate: info.winrate,
                visits: info.visits
            }))
        });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

app.listen(3000, () => {
    console.log('KataGo API service running at http://localhost:3000');
});
```

### Using the API

```bash
curl -X POST http://localhost:3000/analyze \
  -H "Content-Type: application/json" \
  -d '{"moves": [["B","Q16"],["W","D4"],["B","Q4"]]}'
```

---

## Coordinate conversion tools

### Python

```python
def coord_to_gtp(x, y, board_size=19):
    """Convert (x, y) coordinates to GTP format (such as Q16)"""
    letters = 'ABCDEFGHJKLMNOPQRST'
    return f"{letters[x]}{board_size - y}"

def gtp_to_coord(gtp_coord, board_size=19):
    """Convert GTP format to (x, y) coordinates"""
    letters = 'ABCDEFGHJKLMNOPQRST'
    x = letters.index(gtp_coord[0].upper())
    y = board_size - int(gtp_coord[1:])
    return (x, y)

def sgf_to_gtp(sgf_coord, board_size=19):
    """Convert SGF format (such as 'pd') to GTP format (such as 'Q16')"""
    if not sgf_coord or sgf_coord == '':
        return 'pass'
    x = ord(sgf_coord[0]) - ord('a')
    y = ord(sgf_coord[1]) - ord('a')
    return coord_to_gtp(x, y, board_size)

# Example usage
print(coord_to_gtp(15, 3))    # Q16
print(gtp_to_coord("Q16"))    # (15, 3)
print(sgf_to_gtp("pd"))       # Q16
```

### JavaScript

```javascript
function coordToGtp(x, y, boardSize = 19) {
    const letters = 'ABCDEFGHJKLMNOPQRST';
    return `${letters[x]}${boardSize - y}`;
}

function gtpToCoord(gtpCoord, boardSize = 19) {
    const letters = 'ABCDEFGHJKLMNOPQRST';
    const x = letters.indexOf(gtpCoord[0].toUpperCase());
    const y = boardSize - parseInt(gtpCoord.slice(1));
    return { x, y };
}

function sgfToGtp(sgfCoord, boardSize = 19) {
    if (!sgfCoord || sgfCoord === '') return 'pass';
    const x = sgfCoord.charCodeAt(0) - 'a'.charCodeAt(0);
    const y = sgfCoord.charCodeAt(1) - 'a'.charCodeAt(0);
    return coordToGtp(x, y, boardSize);
}
```

---

## Error handling

### Common errors

| Error | Cause | Solution |
|------|------|---------|
| `Could not load model` | Wrong model path | Use an absolute path |
| `No GPU found` | GPU not set up correctly | Check the driver or use the CPU version |
| `Out of memory` | Not enough GPU memory | Reduce `nnMaxBatchSize` |
| `Invalid JSON` | Badly formatted request | Check that the JSON is valid |

### Robust error handling

```python
import json
import subprocess
import time

class RobustKataGoEngine:
    def __init__(self, katago_path, model_path, config_path, max_retries=3):
        self.katago_path = katago_path
        self.model_path = model_path
        self.config_path = config_path
        self.max_retries = max_retries
        self.process = None
        self._start_engine()

    def _start_engine(self):
        if self.process:
            self.process.terminate()

        self.process = subprocess.Popen(
            [self.katago_path, "analysis", "-model", self.model_path, "-config", self.config_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,  # Not read, so discard it; a full buffer would block KataGo
            text=True,
            bufsize=1
        )
        time.sleep(2)  # Wait for the engine to start

    def analyze(self, query, timeout=30):
        for attempt in range(self.max_retries):
            try:
                query_str = json.dumps(query) + "\n"
                self.process.stdin.write(query_str)
                self.process.stdin.flush()

                # Set a read timeout
                import select
                ready, _, _ = select.select(
                    [self.process.stdout], [], [], timeout
                )

                if ready:
                    response_line = self.process.stdout.readline()
                    return json.loads(response_line)
                else:
                    raise TimeoutError("Analysis timed out")

            except Exception as e:
                print(f"Attempt {attempt + 1} failed: {e}")
                if attempt < self.max_retries - 1:
                    self._start_engine()
                else:
                    raise

    def close(self):
        if self.process:
            self.process.terminate()
            self.process.wait()
```

---

## Performance optimization

### Batch processing

```python
def batch_analyze(engine, queries):
    """Send several queries at once to improve efficiency"""
    results = {}

    # Send all queries
    for query in queries:
        query_str = json.dumps(query) + "\n"
        engine.process.stdin.write(query_str)
    engine.process.stdin.flush()

    # Collect all responses
    for _ in queries:
        response_line = engine.process.stdout.readline()
        result = json.loads(response_line)
        results[result['id']] = result

    return results
```

### Adjusting settings

Put these in `analysis_example.cfg`, choosing one of the two sets below. Set `maxVisits` for each analysis in the request.

High throughput (analyzing many positions at once):

```ini
numAnalysisThreads = 8
numSearchThreadsPerAnalysisThread = 4
nnMaxBatchSize = 32
```

Low latency (responding to a single position in real time):

```ini
numAnalysisThreads = 1
numSearchThreadsPerAnalysisThread = 8
nnMaxBatchSize = 8
```

---

## Further reading

- [Basic usage](/en/knowledge/ai-go/kata-go/hands-on/basic-usage/) — GTP and Analysis Engine commands
- [Understand Go AI in one article](/en/knowledge/ai-go/how-it-works/) — how the technology works
- [A guide to the KataGo source code](/en/knowledge/ai-go/technical/source-code/) — a closer look at the code
