---
title: "A Timeline of Go AI"
description: "Key milestones in the development of Go AI from 1968 to 2025"
path: "/en/knowledge/ai-go/overview/timeline/"
kind: "knowledge"
order: 2
datePublished: "2026-02-21"
dateModified: "2026-12-23"
---

Go was once seen as one of the hardest challenges in artificial intelligence because of its enormous search space (about 10^170 possible positions). This timeline follows Go AI from "impossible" to "beyond human".

<p class="key-answer" data-question="What is the timeline of Go AI?">Go AI passed through a pre-AI era (1968-2005, reaching only amateur level) and an era of Monte Carlo tree search, or MCTS (2006-2015, with Crazy Stone bringing the breakthrough). In 2016, AlphaGo used deep learning to defeat a top human player, and AI has since gone on to surpass humans in every respect.</p>

## The pre-AI era (1968-2005)

### 1968 - The first Go program

Zobrist developed the first Go program, which could just about beat a beginner.

### 1970-2005 - The limits of traditional methods

- Rule-based expert systems
- Minimax + alpha-beta pruning
- The strongest programs were still at amateur kyu level, below 1-dan

**Why is Go so hard?**

| Game | Average branching factor | State space |
|------|-------------|---------|
| Tic-tac-toe | 4 | 10^3 |
| Chess | 35 | 10^47 |
| Go | 250 | 10^170 |

---

## The MCTS era (2006-2015)

### 2006 - The Monte Carlo tree search breakthrough

Rémi Coulom applied Monte Carlo methods to Go and developed Crazy Stone.

**Core innovations**:
- No evaluation function needed
- Win rates estimated through random simulation
- The four steps of MCTS: Select → Expand → Simulate → Backprop

**Related animations**:
- 🎬 C1: Random sampling ↔ Monte Carlo integration
- 🎬 C5: The four steps of MCTS ↔ Tree traversal

### 2008 - MoGo beats a professional for the first time

MoGo defeated 8-dan professional Kim MyungWan with a nine-stone handicap, proving the potential of MCTS.

### 2012 - Zen reaches amateur 6-dan

The Japanese program Zen reached amateur 6-dan level. It was the strongest Go AI of its time.

---

## The AlphaGo era (2015-2017)

### October 2015 - AlphaGo beats Fan Hui

Google DeepMind's AlphaGo defeated European champion Fan Hui (2-dan professional) 5:0.

**Core innovations**:
- Policy Network: predicts the probability distribution of the next move
- Value Network: evaluates the win rate in the current position
- Combined with MCTS: neural networks guide the search and evaluate positions together with fast simulations

**Related animations**:
- 🎬 E1: Policy network ↔ Policy distribution
- 🎬 E2: Value network ↔ Value function

### March 2016 - AlphaGo beats Lee Sedol

AlphaGo defeated world champion Lee Sedol 4:1 and stunned the world.

**Move 37, the "divine move"**:
- In game two, AlphaGo played a shoulder hit that no human had ever considered
- Experts commented, "This is not a move a human would play"
- It ultimately proved to be the key to victory

### May 2017 - AlphaGo beats Ke Jie

AlphaGo defeated Ke Jie, then ranked number one in the world, 3:0. This confirmed that AI had surpassed the best human players.

### October 2017 - AlphaGo Zero is published

DeepMind published AlphaGo Zero, which taught itself from scratch without any human game records.

**Remarkable results**:
- Surpassed the AlphaGo that beat Lee Sedol in 3 days
- Surpassed AlphaGo Master in 21 days
- Became the strongest ever in 40 days

**Core innovations**:
- One network with two output heads (Policy + Value)
- Pure self-play, with no human game records
- A simpler architecture and stronger play

**Related animations**:
- 🎬 E5: Self-play ↔ Fixed-point convergence
- 🎬 E7: Starting from scratch ↔ Self-organization

### December 2017 - AlphaZero is published

AlphaZero applied the same architecture to chess and shogi, and surpassed human level in both.

---

## The open-source era (2018-2019)

### 2018 - Leela Zero reaches superhuman level

Belgian developer Gian-Carlo Pascutto started the Leela Zero project, trained in a distributed way by the community.

**Why it matters**:
- It proved that the AlphaGo Zero method could be reproduced
- Being open source, it made top-level Go AI available to everyone

### 2019 - KataGo is released

David Wu released KataGo, which reached greater strength with fewer resources.

**Core breakthroughs**:
- About 50 times the training efficiency of ELF OpenGo
- Fewer than 30 GPUs × 19 days = surpassed ELF OpenGo
- Fully open source (MIT license)

**Related animations**:
- 🎬 E3: Dual-head network ↔ Multi-task learning
- 🎬 F5: Compute scaling ↔ Scaling laws

---

## The era of practical application (2020-present)

### 2020 - Distributed training for KataGo

The KataGo Training project was launched, with volunteers around the world contributing computing power for distributed training.

### 2021-2022 - AI becomes part of professional training

- South Korean national team: trains with KataGo and ELF OpenGo
- Chinese national team: uses Tencent's Fine Art
- Nihon Ki-in (Japan): gradually accepts AI assistance

### 2023-2025 - Humans and AI side by side

- AI review becomes a standard part of training
- AI keeps discovering new joseki
- Human players learn from the way AI plays
- "AI style" becomes the mainstream way to play

---

## The evolution of the technology

```
1968-2005     Traditional methods (rules, search) → Amateur kyu level
    │
    ↓
2006-2015     MCTS (random simulation) → Amateur 6-dan
    │
    ↓
2015-2017     AlphaGo (deep learning + MCTS) → Beyond human level
    │
    ↓
2017-2019     AlphaGo Zero/KataGo (pure self-play) → Greater efficiency
    │
    ↓
2020-present  Practical application (training, analysis, teaching) → Humans and AI side by side
```

## Key figures compared

| System | Year | Training resources | Strength |
|------|------|---------|------|
| Traditional programs | 2005 | N/A | Amateur kyu level |
| Zen | 2012 | N/A | Amateur 6-dan |
| AlphaGo (Lee) | 2016 | Several months of training (48 TPUs in match play) | Surpassed the world champion |
| AlphaGo Zero | 2017 | 3 days of training (4 TPUs in match play) | Beat AlphaGo 100:0 |
| KataGo | 2019 | Fewer than 30 GPUs × 19 days | Surpassed ELF OpenGo |
| KataGo | 2024 | Distributed training | Still improving |

## Further reading

- [Ecosystem map](/en/knowledge/ai-go/overview/landscape/) — A comparison of AI engines, tools and platforms
- [Go AI explained in one article](/en/knowledge/ai-go/how-it-works/) — A closer look at how the technology works
- [KataGo's key innovations](/en/knowledge/ai-go/how-it-works/katago-innovations/) — The secret behind the 50-fold efficiency gain
