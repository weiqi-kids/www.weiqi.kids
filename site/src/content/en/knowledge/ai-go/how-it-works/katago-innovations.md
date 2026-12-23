---
title: "KataGo's Key Innovations"
description: "How KataGo surpassed ELF OpenGo with about 50 times the training efficiency"
path: "/en/knowledge/ai-go/how-it-works/katago-innovations/"
kind: "knowledge"
order: 3
datePublished: "2026-02-21"
dateModified: "2026-12-23"
---

KataGo is an open-source Go AI released by David Wu in 2019. It reaches greater strength with fewer resources. This article takes a close look at its technical innovations.

<p class="key-answer" data-question="What did KataGo improve over AlphaGo?">KataGo's key innovations over AlphaGo are that it is fully open source (MIT license), that it surpassed ELF OpenGo through efficient training on fewer than 30 GPUs over 19 days, and that it adds score and territory outputs as well as support for multiple rule sets. Both training efficiency and features improved greatly.</p>

## Why do we need KataGo?

### The problems with AlphaGo

| Problem | Details |
|------|------|
| **Closed source** | DeepMind never released AlphaGo's code |
| **Resource demands** | Its successor AlphaZero used 5000 TPUs for training |
| **Not reproducible** | Ordinary developers could not train it themselves |
| **Limited features** | It outputs only policy and win rate |

### KataGo's solutions

| Feature | Details |
|------|------|
| **Fully open source** | MIT license, public code |
| **Efficient training** | Fewer than 30 GPUs × 19 days = surpassed ELF OpenGo |
| **Rich features** | Win rate, score, territory, multiple rule sets |
| **Continuous updates** | Distributed training by the community keeps improving it |

---

## The secret behind the 50-fold efficiency gain

### Efficiency compared

| System | Training resources | Strength reached |
|------|---------|---------|
| AlphaGo Zero | 3 days of self-play training (4 TPUs in match play) | Surpassed AlphaGo |
| ELF OpenGo | 2000 GPUs × about 2 weeks | Top level |
| Leela Zero | Distributed community training over several years | Later versions surpassed ELF OpenGo |
| KataGo | Fewer than 30 GPUs × 19 days | Surpassed ELF OpenGo |

**Efficiency gain**: About **50 times** (relative to ELF OpenGo); the paper estimates about 10 times relative to Leela Zero

### The key innovations at a glance

| Innovation | Effect |
|------|------|
| Integrated multi-head network | Less computation, more output information |
| Auxiliary training targets | Faster learning, better understanding of positions |
| Playout cap randomization | More games from the same computing power, which improves Value training |
| Global pooling | Better whole-board judgment |
| Dynamic batched inference | Better GPU utilization (AlphaGo Zero also used batched inference) |

---

## Innovation 1: An integrated multi-head network

### How it differs from AlphaGo Zero

**AlphaGo Zero**:
```
Input → Shared convolutional layers → Policy Head
                                    → Value Head
```

**KataGo**:
```
Input → Shared convolutional layers → Policy Head
                                    → Value Head
                                    → Score Head (points)
                                    → Ownership Head (territory)
```

### Multi-head network architecture

```mermaid
flowchart TB
    A["Board input<br/>(19×19×22)"] --> B["Initial convolution"]
    B --> C["Residual tower<br/>(20-60 residual blocks)<br/>+ global pooling"]
    C --> P["Policy Head"]
    C --> V["Value Head"]
    C --> S["Score Head"]
    C --> O["Ownership Head"]
    C --> X["Other auxiliary heads"]
    P --> P1["362 probabilities<br/>(361 points + pass)"]
    V --> V1["Win rate<br/>(-1~+1)"]
    S --> S1["Score difference<br/>(points)"]
    O --> O1["361 ownership probabilities"]
    X --> X1["Various auxiliary predictions"]
```

**Related animations**:
- 🎬 E3: Dual-head network ↔ Multi-task learning
- 🎬 E11: Residual tower ↔ Multi-stage processing
- 🎬 D12: Residual connection ↔ Parallel circuit

### What the multiple outputs offer

| Output head | Function | Use |
|--------|------|------|
| **Policy** | Probability distribution of the next move | Guides the MCTS search |
| **Value** | Win rate prediction | Evaluates the position |
| **Score** | Score prediction | Fine-grained positional judgment |
| **Ownership** | Territory prediction | Visual analysis |

---

## Innovation 2: Auxiliary training targets

### The problem with the traditional method

AlphaGo Zero trains on only two targets:
- Policy: predict the MCTS search result
- Value: predict the final result

**The problem**: The learning signal is sparse and convergence is slow.

### KataGo's solution

Add several auxiliary training targets:

```python
loss = (
    policy_loss +              # Predict the search result
    value_loss +               # Predict the winner
    score_loss +               # Predict the score difference
    ownership_loss +           # Predict who owns each point
    auxiliary_loss_1 + ...     # Other auxiliary targets
)
```

### List of auxiliary targets

| Target | Details | Effect |
|------|------|------|
| **Score** | Predicts the final score difference | More precise positional judgment |
| **Ownership** | Predicts who owns each point | Better local understanding |
| **Future Position** | Predicts future board states | Better reasoning |
| **TD Lambda** | Multi-step temporal difference | More stable value estimates |

**Related animations**:
- 🎬 J1: Policy entropy ↔ Shannon entropy
- 🎬 J2: KL divergence ↔ Relative entropy
- 🎬 H7: TD learning ↔ Incremental estimation

---

## Innovation 3: Playout cap randomization

### The problem with the traditional method

When AlphaGo Zero trains:
- Every move uses a **fixed number** of MCTS playouts (1600)
- A whole game yields only one win-or-loss result, so training data for Value is scarce
- Fewer playouts would allow more games, which helps Value, but Policy needs more playouts to learn well

### KataGo's solution

**Randomly choose the number of playouts for each move**, with a full search on a small share of moves and a fast search on the rest:

```python
def get_playout_cap():
    # Called once per move; 25% get a full search, the rest a fast search
    if random.random() < 0.25:
        return 600  # Full search, recorded as training data
    return 100      # Fast search, not recorded
```

After two days of training, these two numbers rise gradually to 1000 and 200.

### Effect

| Search type | Role |
|---------|---------|
| Fast search (100-200) | Finishes games quickly, giving Value more results to learn from |
| Full search (600-1000) | Provides high-quality training targets for Policy |

**Result**: The paper's ablation experiments estimate that this technique speeds up training by about 1.37 times.

**Related animations**:
- 🎬 C2: Law of large numbers ↔ Convergence
- 🎬 K6: SGD noise ↔ Randomness
- 🎬 L1: Overfitting ↔ Over-adaptation

---

## Innovation 4: Global pooling

### The problem with traditional CNNs

A convolutional neural network sees only **local** features:
- A 3×3 kernel sees only 9 points
- Even with many stacked layers, the receptive field is limited
- Whole-board information, such as the overall score and spheres of influence, is hard to capture

### KataGo's solution

Add **global pooling** to the residual blocks:

```mermaid
flowchart TB
    Input["Local convolutional features<br/>(19×19×C)"]
    Input --> Conv["Further convolution"]
    Input --> Pool["Global average pooling"]
    Pool --> Size["(1×1×C)"]
    Size --> FC["Fully connected layer"]
    Conv --> Merge["Merge<br/>(concat or addition)"]
    FC --> Merge
    Merge --> Output["Merged features"]
```

### Implementation details

```python
class GlobalPoolingBlock(nn.Module):
    def forward(self, x):
        # x: (batch, channels, 19, 19)

        # Local path
        local = self.conv(x)

        # Global path
        global_pool = x.mean(dim=[2, 3])  # (batch, channels)
        global_fc = self.fc(global_pool)  # (batch, channels')
        global_broadcast = global_fc.unsqueeze(2).unsqueeze(3)
        global_broadcast = global_broadcast.expand(-1, -1, 19, 19)

        # Merge
        return local + global_broadcast
```

**Related animations**:
- 🎬 G1: High-dimensional representation ↔ Vector space
- 🎬 D11: Pooling ↔ Downsampling
- 🎬 D14: Attention mechanism ↔ Selective focus

---

## Innovation 5: Dynamic batched inference

AlphaGo Zero already used batched inference and virtual loss, and KataGo builds on the same approach.

### The MCTS bottleneck

The MCTS search process:
1. Select a node
2. **Neural network inference** (the slowest step)
3. Backpropagate the update
4. Repeat

**The problem**: If only one position is evaluated at a time, GPU utilization is very low.

### The solution: virtual loss + batching

```python
class ParallelMCTS:
    def search(self, batch_size=8):
        nodes_to_evaluate = []

        # Select several nodes at once
        for _ in range(batch_size):
            node = self.select_with_virtual_loss()
            nodes_to_evaluate.append(node)

        # Batched inference
        states = [n.state for n in nodes_to_evaluate]
        policies, values = self.network.batch_evaluate(states)

        # Backpropagate the updates (and remove the virtual loss)
        for node, policy, value in zip(nodes_to_evaluate, policies, values):
            node.backpropagate(value)
            node.remove_virtual_loss()
```

**Related animations**:
- 🎬 C9: Virtual loss ↔ Repulsive force
- 🎬 E9: Distributed training ↔ Parallel computing

---

## Summary of the technical innovations

### AlphaGo Zero vs. KataGo

| Aspect | AlphaGo Zero | KataGo |
|------|-------------|--------|
| **Network architecture** | 2 heads (Policy + Value) | **4+ heads** (adds Score and Ownership) |
| **Whole-board information** | Convolution only | **Global pooling** |
| **Number of playouts** | Fixed | **Randomized for each move** |
| **Training targets** | 2 | **Several auxiliary targets** |
| **Inference efficiency** | Batched inference | Batched inference |

### Where the efficiency gain comes from

```
Speedups from the paper's ablation experiments (about 9.1x combined)

├── Auxiliary score and ownership targets        1.65x
├── Global pooling                               1.60x
├── Go-specific features and optimizations       1.55x
├── Playout cap randomization                    1.37x
├── Auxiliary policy targets                     1.30x
└── Forced playouts and policy target pruning    1.25x
```

The author believes 9.1 times understates the real effect. The rest of the gap with ELF OpenGo may come from infrastructure and implementation.

---

## Practical features

### Support for multiple rule sets

KataGo supports many sets of Go rules:

| Rules | Notes |
|------|------|
| Chinese rules | Area scoring |
| Japanese rules | Territory scoring |
| Korean rules | Similar to Japanese rules |
| AGA rules | American rules |
| Tromp-Taylor | Common in computer Go |
| New Zealand | New Zealand rules |

### Adjusting playing strength

```json
{
  "maxVisits": 100,      // Reduce the number of visits
  "overrideSettings": {
    "humanSLProfile": "rank_5d"  // Imitate how a human 5-dan plays
  }
}
```

`humanSLProfile` works only with a model trained on human games (loaded with `-human-model`).

### Analysis Engine

KataGo's Analysis Engine provides a rich JSON API:

```json
{
  "id": "query1",
  "moves": [["B", "Q16"], ["W", "D4"]],
  "rules": "chinese",
  "analyzeTurns": [0, 1, 2]
}
```

---

## Further reading

- [Concept quick reference](/knowledge/interactive/animations/) — 109 animated concepts
- [Run your first Go AI in 30 minutes](/en/knowledge/ai-go/kata-go/hands-on/) — Install KataGo yourself
- [A guide to the KataGo source code](/en/knowledge/ai-go/technical/source-code/) — Explore the code
- [How KataGo is trained](/en/knowledge/ai-go/technical/training/) — The principles of self-play training
