---
title: "Go AI Explained in One Article"
description: "From AlphaGo to KataGo: a complete explanation of how Go AI works"
path: "/en/knowledge/ai-go/how-it-works/"
kind: "knowledge"
order: 1
datePublished: "2026-02-21"
dateModified: "2026-12-23"
---

After reading this article, you will be able to:
- Understand why Go is especially hard for AI
- Explain how AlphaGo combines neural networks with tree search
- Describe how self-play training works
- Know what KataGo improved over AlphaGo

<p class="key-answer" data-question="How does Go AI work?">At its core, Go AI uses deep neural networks to evaluate positions and suggest moves. It combines them with Monte Carlo tree search (MCTS) to focus on the most promising moves among roughly 10^170 possible positions, and it grows stronger by continually generating game records through self-play.</p>

---

## 1. Why is Go so hard?

### The curse of the search space

Go has about **10^170** legal positions. How big is that?

| Compared with | Order of magnitude |
|---------|--------|
| Atoms in the universe | 10^80 |
| Legal Go positions | 10^170 |
| Legal chess positions | 10^47 |

There are about 250 legal choices per move on average, and a game lasts about 150 moves. Traditional exhaustive search is simply impossible.

**Related animations**:
- 🎬 B2: Combinatorial explosion ↔ Exponential explosion — How the number of move combinations explodes
- 🎬 B8: Branching factor explosion ↔ Exponential explosion — Why 250^150 is out of reach
- 🎬 F1: Complexity scaling ↔ State space explosion — The branching factor of an N×N board

### The difficulty of evaluation

In chess, you can simply add up piece values (queen = 9, rook = 5...). In Go, you can't:
- The value of a stone depends on the stones around it
- Territory has to be surrounded, and its borders are often unclear
- Abstract ideas such as thickness and outside influence are hard to quantify

This is why Go was called the "holy grail of AI". Before 2016, it was generally thought that AI was at least 10 years away from beating a human professional.

**Related animations**:
- 🎬 A1: Grid state ↔ Discrete lattice — How the board is represented
- 🎬 A8: State encoding ↔ Three-state system — Encoding `{empty, black, white}`

---

## 2. The limits of traditional methods

### Minimax + alpha-beta pruning

The core algorithm of traditional board game AI:

```
The idea behind Minimax:
- Our side: choose the move that is best for us (max)
- Opponent: assume the opponent also picks their best move (min)
- Alternate between the two to build a game tree
```

**The problem**: Search depth is limited. Even with alpha-beta pruning to cut down the computation, Go's branching factor (~250) is still too large.

**Related animations**:
- 🎬 B3: Minimax ↔ Saddle point — The mathematical meaning of minimax
- 🎬 B7: Alpha-beta pruning ↔ Destructive interference — How to cut wasted search

### Pure Monte Carlo tree search (MCTS)

The breakthrough of 2006: no evaluation function needed.

```
The four steps of MCTS:
1. Selection: choose a promising node
2. Expansion: add a new child node
3. Simulation: play randomly to the end of the game
4. Backpropagation: pass the result back up the tree
```

**Progress**: For the first time, AI reached amateur dan level.

**The problem**: Random simulation is too inaccurate. It takes a huge number of simulations to get a reliable estimate of the win rate.

**Related animations**:
- 🎬 C5: The four steps of MCTS ↔ Tree traversal — Select→Expand→Simulate→Backprop
- 🎬 C1: Random sampling ↔ Monte Carlo integration — How random playouts work
- 🎬 C3: Exploration vs. exploitation ↔ Free energy trade-off — What the UCB formula means

---

## 3. AlphaGo's breakthrough

### The key insight

**Use neural networks to guide MCTS, so that evaluating a position no longer depends on random simulation alone**.

AlphaGo trained two neural networks:

| Network | Input | Output | Role |
|------|------|------|------|
| **Policy Network** | Board state | Probability of playing at each point | "Where should I play next?" |
| **Value Network** | Board state | A single number (-1 to +1) | "Who is winning this position?" |

**Related animations**:
- 🎬 E1: Policy network ↔ Policy distribution — What the Policy Network outputs
- 🎬 E2: Value network ↔ Value function — What the Value Network outputs
- 🎬 D9: Convolution ↔ Spatial filtering — How a CNN processes the board

### Policy Network

Input: a 19×19 board encoded as multiple feature planes (black stones, white stones, liberties, history...)

Output: 361 probabilities, one for the likelihood of playing at each point

```
Board state → CNN → Softmax → [0.01, 0.02, ..., 0.15, ..., 0.01]
                                 ↑ Position 42 has a probability of 15%
```

**Role**: It tells MCTS which points are worth exploring, which greatly narrows the search.

### Value Network

Input: the same board state

Output: a single number representing the win rate in the current position

```
Board state → CNN → Tanh → 0.72 (equivalent to an 86% win rate for Black)
```

**Role**: It evaluates the position directly. The original AlphaGo gave equal weight to this value and to the result of a fast simulation to the end of the game. Only AlphaGo Zero did away with simulation completely.

### Combining neural networks with MCTS

AlphaGo uses the **PUCT** (Predictor Upper Confidence Bounds applied to Trees) formula to select nodes:

```
Selection score = Q(s,a) + c × P(s,a) × √(N(s)) / (1 + N(s,a))

Where:
- Q(s,a): average value of the action (from the Value Network)
- P(s,a): prior probability of the action (from the Policy Network)
- N(s): number of visits to the parent node
- N(s,a): number of visits to the action
- c: exploration constant
```

**In plain terms**:
- The Policy Network likes the move → P(s,a) is high → explore it first
- The node has been explored less → N(s,a) is small → its score is higher → exploration is encouraged
- The Value Network rates it well → Q(s,a) is high → choose it first

**Related animations**:
- 🎬 E4: PUCT formula ↔ Biased diffusion — The mathematics of policy-guided search
- 🎬 C3: Exploration vs. exploitation ↔ Free energy trade-off — The balance within the formula

### The search process illustrated

```mermaid
flowchart TB
    Root["Root node (current position)"] --> A["Node A<br/>P=0.3, Q=0.6<br/>N=100"]
    Root --> B["Node B<br/>P=0.5, Q=0.4<br/>N=20"]
    Root --> C["Node C<br/>P=0.1, Q=0.7<br/>N=5"]
    A --> A1["Node A1"]
    A --> A2["Node A2"]
```

**Search steps**:
1. Start at the root node and use PUCT to select a child node
2. Move down the tree until you reach a leaf node
3. Evaluate the leaf node with the Value Network (the original AlphaGo also ran a fast simulation)
4. Pass the evaluation back up, updating the Q value of every node on the path
5. Repeat thousands of times
6. Choose the action with the most visits

---

## 4. Training: from human games to beyond human level

### Stage 1: Supervised learning

**Goal**: Learn how human experts play

```
Training data: about 30 million positions from 160,000 games by 6- to 9-dan players on KGS
Input: board state
Label: the human player's next move

Loss function: cross-entropy
Loss = -log(P(the move the human actually played))
```

Result: The Policy Network can predict a human player's next move with 57% accuracy.

**Related animations**:
- 🎬 D3: Forward propagation ↔ Feedforward network
- 🎬 D5: Gradient descent ↔ A ball rolling downhill

### Stage 2: Reinforcement learning

**Goal**: Go beyond human level

Supervised learning can only take AI as far as humans have gone. Going further requires **self-play**:

```
The self-play training loop:

1. Use the current Policy Network to play both Black and White
2. Play complete games and record every move
3. Update the Policy Network based on the final result
   - Winning side: increase the probability of those actions
   - Losing side: decrease the probability of those actions
4. Repeat for millions of games
```

This is the core of **reinforcement learning**: working backward from the outcome (win or loss) to judge the process (how good each move was).

**Related animations**:
- 🎬 H4: Policy gradient ↔ Policy gradient method
- 🎬 H5: Experience replay ↔ Experience buffer

### Stage 3: Training the Value Network

```
Training data: games generated by self-play
Input: board state
Label: final result (+1 or -1)

Loss function: mean squared error
Loss = (V(s) - actual result)²
```

### The self-play cycle

```
Initial model → Self-play → Collect game records → Train a new model → Stronger model → Repeat
```

**Related animations**:
- 🎬 E5: Self-play ↔ Fixed-point convergence — How the system settles toward stability
- 🎬 H1: MDP ↔ Markov chain — A mathematical model of state transitions
- 🎬 E6: Playing strength curve ↔ S-curve growth — How Elo grows

---

## 5. AlphaGo Zero: starting from scratch

In 2017, DeepMind released AlphaGo Zero and proved that **human game records are not needed at all**.

### How it differs from the original AlphaGo

| Aspect | AlphaGo | AlphaGo Zero |
|------|---------|--------------|
| Human game records | Required | **Not required** |
| Network architecture | Separate Policy + Value | **One network with two output heads** |
| Input features | 48 feature planes | **17 feature planes** |
| Training time | Months | **3 days** |
| Strength | Beat Lee Sedol | **Beat the original AlphaGo 100:0** |

### Why is starting from scratch stronger?

1. **Human games carry bias**: Humans have blind spots, and an AI that learns from humans inherits them
2. **Self-discovery**: Starting from scratch, AI can find moves that humans never considered
3. **A simpler architecture**: One network and fewer features make training more efficient

**Related animations**:
- 🎬 E7: Starting from scratch ↔ Self-organization
- 🎬 E3: Dual-head network ↔ Multi-task learning

### The remarkable training curve

```
0 hours: Plays at random
3 hours: Plays like a beginner, focused on capturing stones
36 hours: Surpasses AlphaGo Lee, the version that beat Lee Sedol
72 hours: Beats AlphaGo Lee 100 games to 0
```

In 3 days, AlphaGo Zero "rediscovered" Go knowledge that humans had built up over thousands of years, and then went beyond it.

---

## 6. KataGo: faster, stronger, more practical

### Why do we need KataGo?

AlphaGo is closed source, and its successor AlphaZero used thousands of TPUs for training. Ordinary developers cannot use them.

KataGo is an open-source project released by **David Wu** in 2019. Measured against ELF OpenGo, Facebook's open-source replication of AlphaZero, KataGo surpassed it with only:

| Resource | ELF OpenGo | KataGo |
|------|---------|--------|
| Hardware | 2000 GPUs | **Fewer than 30 GPUs** |
| Time | About 2 weeks | **19 days** |
| Efficiency | Baseline | **About 50 times better** |

### AlphaGo vs. KataGo

| Item | AlphaGo | KataGo |
|---------|---------|--------|
| Neural network architecture | Separate networks | **Integrated multi-head network** |
| Training resources | 50 GPUs (the version in the 2016 paper, trained in stages over about 4 weeks) | **Fewer than 30 GPUs, 19 days** |
| Open source | Closed source | **Fully open source** |
| Outputs | Policy + win rate | Policy + win rate + **score + territory** |

### KataGo's key innovations

#### 1. An integrated multi-head network

AlphaGo uses two separate networks (Policy + Value). KataGo uses **a single network with several output heads**:

```mermaid
flowchart TB
    A["Board input"] --> B["Shared trunk<br/>(deep residual network)"]
    B --> P["Policy<br/>(where to play)"]
    B --> V["Value<br/>(who wins)"]
    B --> S["Score<br/>(by how many points)"]
    B --> O["Ownership<br/>(territory)"]
```

**Benefit**: Shared feature extraction reduces computation and yields more information at the same time.

**Related animations**:
- 🎬 E3: Dual-head network ↔ Multi-task learning
- 🎬 D12: Residual connection ↔ Parallel circuit

#### 2. Auxiliary training targets

KataGo predicts more than who will win. It also predicts:
- **Score**: The winning margin in points
- **Ownership**: Who will own each point at the end

These auxiliary targets help the neural network understand positions more deeply instead of only predicting the result.

#### 3. Playout cap randomization

Traditional training: every move uses a fixed number of playouts

KataGo: **randomly chooses the number of playouts for each move**

```
- About 25% of moves use 600 MCTS playouts (full search, recorded as training data)
- The rest use 100 MCTS playouts (fast search, not recorded)
- After two days of training, these rise gradually to 1000 and 200
```

**Benefit**: The same computing power completes more games, so Value has more results to learn from, while Policy still gets high-quality search results.

#### 4. Global pooling

A traditional CNN sees only local features. KataGo adds global pooling layers so that the network can take in the whole board:

```
Local convolutional features → Global average pooling → Combine with local features → Better whole-board judgment
```

**Related animations**:
- 🎬 G1: High-dimensional representation ↔ Vector space
- 🎬 D11: Pooling ↔ Downsampling

---

## 7. Summary: the whole system in one diagram

```mermaid
flowchart TB
    subgraph Training["Training stage"]
        NN1["Neural network"] -->|Self-play| GameData["Game data"]
        GameData -->|Gradient descent update| NN1
    end

    Training -->|Trained model| Inference

    subgraph Inference["Inference stage"]
        Input["Current position"] --> NN2["Neural network"]
        NN2 --> Policy["Policy (guides the search)"]
        NN2 --> Value["Value (evaluates the position)"]
        Policy --> MCTS["MCTS tree search"]
        Value --> MCTS
        MCTS --> BestMove["Best move"]
    end
```

### Key points

1. **Neural networks solve the evaluation problem**: No hand-crafted evaluation function is needed
2. **MCTS solves the search problem**: It searches efficiently under the guidance of the neural network
3. **Self-play generates the data**: Learning starts from scratch, with no human game records
4. **Reinforcement learning keeps improving the system**: It works backward from wins and losses to get steadily stronger

---

## Further reading

- **Want to know more about AlphaGo?** → [AlphaGo in full](/en/knowledge/ai-go/alphago/)
- **Want the details of KataGo?** → [KataGo's key innovations](/en/knowledge/ai-go/how-it-works/katago-innovations/)
- **Looking for a specific concept?** → [Concept quick reference](/knowledge/interactive/animations/)
- **Want to get hands-on?** → [Run your first Go AI in 30 minutes](/en/knowledge/ai-go/kata-go/hands-on/)

---

## References

1. Silver, D., et al. (2016). "Mastering the game of Go with deep neural networks and tree search." *Nature*.
2. Silver, D., et al. (2017). "Mastering the game of Go without human knowledge." *Nature*.
3. Wu, D. (2019). "Accelerating Self-Play Learning in Go." *arXiv*.
4. [KataGo GitHub](https://github.com/lightvector/KataGo)
