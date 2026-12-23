---
title: "KataGo Basic Usage"
description: "A complete guide to using the GTP protocol and the Analysis Engine"
path: "/en/knowledge/ai-go/kata-go/hands-on/basic-usage/"
kind: "knowledge"
order: 3
datePublished: "2026-02-21"
dateModified: "2026-12-23"
---

KataGo has two modes of operation: GTP mode (good for playing games) and the Analysis Engine (good for integrating with other programs).

<div class="key-answer" data-question="What are KataGo's two modes of operation, and what is each one good for?">
<p>KataGo has two modes of operation. GTP mode uses the standard Go Text Protocol and suits games against a person and connections to Go software. The Analysis Engine takes input and gives output as JSON and suits batch analysis and integration with other programs.</p>
</div>

---

## GTP mode

GTP (Go Text Protocol) is the standard protocol that Go programs use to communicate with each other.

### Starting it

```bash
katago gtp -model kata-b18c384.bin.gz -config my_config.cfg
```

### Command format

```
[id] command_name [arguments]
```

Response format:
```
=[id] response_data     # Success
?[id] error_message     # Failure
```

### Common commands

#### Program information

```
name
= KataGo

version
= 1.19.0

list_commands
= name
version
boardsize
...
```

#### Board setup

```
boardsize 19
=

komi 7.5
=

clear_board
=

kata-set-rules chinese
=
```

#### Playing moves

```
play black Q16
=

play white D4
=

genmove black
= Q4

undo
=

showboard
=
```

### KataGo extension commands

#### kata-analyze

Analyzes the current position in real time:

```
kata-analyze black 100
```

Parameters:
- Color (black/white)
- Reporting interval (in 1/100 second; `100` means once per second)

The search keeps running until you enter the next command.

Output:

```
info move Q3 visits 523 winrate 0.5432 scoreMean 2.31 prior 0.1234 pv Q3 R4 Q5
info move D4 visits 312 winrate 0.5123 scoreMean 1.82 prior 0.0987 pv D4 C6 E3
```

#### Output fields

| Field | Description |
|------|------|
| `move` | Move location |
| `visits` | Number of search visits |
| `winrate` | Win rate (0-1) |
| `scoreMean` | Expected score difference in points |
| `prior` | Prior probability from the neural network |
| `pv` | Principal variation (main line) |

#### kata-raw-nn

Gets the raw neural network output:

```
kata-raw-nn 0
```

#### Adjusting strength

```
kata-set-param maxVisits 100      # Weaker
kata-set-param maxVisits 10000    # Stronger
```

---

## Analysis Engine

The Analysis Engine communicates in JSON, which makes it better suited to use from code.

### Starting it

```bash
katago analysis -model kata-b18c384.bin.gz -config analysis_example.cfg
```

### Request format

Each request is one line of JSON (the examples on this page are split over several lines for readability; put everything on one line when you send it):

```json
{
  "id": "query1",
  "moves": [["B","Q16"],["W","D4"],["B","Q4"]],
  "rules": "chinese",
  "komi": 7.5,
  "boardXSize": 19,
  "boardYSize": 19,
  "analyzeTurns": [2]
}
```

### Request fields

| Field | Required | Description |
|------|------|------|
| `id` | Yes | Query identifier |
| `moves` | Yes | Sequence of moves |
| `initialStones` | No | Initial stones |
| `rules` | Yes | Name of the ruleset |
| `komi` | No (recommended) | Komi |
| `boardXSize` | Yes | Board width |
| `boardYSize` | Yes | Board height |
| `analyzeTurns` | No | Turn numbers to analyze |
| `maxVisits` | No | Overrides the number of search visits in the config |

### Response format

```json
{
  "id": "query1",
  "turnNumber": 2,
  "moveInfos": [
    {
      "move": "D16",
      "visits": 1234,
      "winrate": 0.5678,
      "scoreMean": 3.21,
      "scoreStdev": 15.4,
      "prior": 0.0892,
      "order": 0,
      "pv": ["D16", "Q10", "R14"]
    }
  ],
  "rootInfo": {
    "visits": 5000,
    "winrate": 0.5234,
    "scoreLead": 2.1
  }
}
```

### Response fields

#### moveInfos

| Field | Description |
|------|------|
| `move` | Move coordinate |
| `visits` | Number of search visits |
| `winrate` | Win rate |
| `scoreMean` | Expected score difference in points |
| `prior` | Prior probability from the neural network |
| `order` | Rank (0 = best) |
| `pv` | Moves in the principal variation |

#### rootInfo

| Field | Description |
|------|------|
| `visits` | Total number of search visits |
| `winrate` | Win rate in the current position |
| `scoreLead` | Current lead in points |

### Advanced options

#### Getting an ownership map

```json
{
  "id": "ownership_query",
  "moves": [...],
  "rules": "chinese",
  "komi": 7.5,
  "boardXSize": 19,
  "boardYSize": 19,
  "analyzeTurns": [10],
  "includeOwnership": true
}
```

The `ownership` array: each value is between -1 and +1. When the config file has `reportAnalysisWinratesAs = BLACK`, -1 is White's territory and +1 is Black's territory.

#### Getting the policy distribution

```json
{
  "includePolicy": true
}
```

---

## Coordinate system

```
   A B C D E F G H J K L M N O P Q R S T
19 . . . . . . . . . . . . . . . . . . . 19
18 . . . . . . . . . . . . . . . . . . . 18
...
 1 . . . . . . . . . . . . . . . . . . .  1
   A B C D E F G H J K L M N O P Q R S T
```

**Note**: the letter I is not used, to avoid confusion with the number 1.

### Converting coordinates

```python
def coord_to_gtp(x, y, board_size=19):
    letters = 'ABCDEFGHJKLMNOPQRST'
    return f"{letters[x]}{board_size - y}"

def gtp_to_coord(gtp_coord, board_size=19):
    letters = 'ABCDEFGHJKLMNOPQRST'
    x = letters.index(gtp_coord[0].upper())
    y = board_size - int(gtp_coord[1:])
    return (x, y)
```

---

## Common usage patterns

### Playing a game

```
boardsize 19
komi 7.5
play black Q16
genmove white
play black Q4
genmove white
...
```

### Batch analysis

Analyze every move in a game:

```python
for i in range(len(moves)):
    result = engine.analyze(moves[:i+1])
    print(f"Move {i+1}: win rate {result['rootInfo']['winrate']:.1%}")
```

### Real-time analysis

```
kata-analyze black 50
```

Outputs analysis results every 0.5 seconds.

---

## Performance tuning

### Search settings

```ini
maxVisits = 1000      # More accurate
maxTime = 10          # At most 10 seconds per move
```

### Multithreading

```ini
numSearchThreads = 8
numNNServerThreadsPerModel = 2
nnMaxBatchSize = 16
```

---

## Further reading

- [Integrate KataGo into your project](/en/knowledge/ai-go/kata-go/hands-on/integration/) — Python/Node.js API
- [KataGo's key innovations](/en/knowledge/ai-go/how-it-works/katago-innovations/) — the technical details
