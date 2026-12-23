---
title: "What Can Go AI Do?"
description: "The core features of Go AI: win rate prediction, score analysis, territory estimates and game review"
path: "/en/knowledge/ai-go/overview/"
kind: "knowledge"
order: 1
datePublished: "2026-02-21"
dateModified: "2026-06-21"
---

Before getting into the technical details, let's look at what modern Go AI can do. These features will help you see why Go AI matters and how it is useful in practice.

<p class="key-answer" data-question="What can Go AI do?">After every move, modern Go AI can instantly calculate each side's win rate, predict the lead in points (with a confidence interval), and estimate the probability of who will own each part of the board. It also helps with game review, so players can judge positions precisely, find their mistakes and discover better moves.</p>

## Core features

### 1. Real-time win rate prediction

AI can calculate each side's win rate right after every move.

```
Current position: Black win rate 62.3%
                  White win rate 37.7%

Effect of the last move: Black win rate +5.2% (good move)
```

**How it works**: The Value Network takes the board state as input and outputs a number from -1 to +1, which represents the estimated win rate in the current position.

### 2. Score prediction

AI can tell you not only who is winning, but by how many points.

```
Prediction: Black leads by 7.5 points
Confidence interval: 5.5 - 9.5 points (95%)
```

**How it works**: KataGo's multi-head network outputs the win rate and the score at the same time, which gives a more precise judgment of the position.

### 3. Territory estimates

AI can show the probability of who will own each point at the end of the game.

```
Territory map:
■ Secure Black territory (>90%)
▪ Likely Black territory (60-90%)
· Contested area
▫ Likely White territory (60-90%)
□ Secure White territory (>90%)
```

**How it works**: The Ownership Head predicts the probability that each point will belong to Black or White at the end of the game.

### 4. Candidate move analysis

AI shows the moves it considers best, with details for each one.

| Rank | Point | Win rate | Score | Visits |
|------|------|------|------|---------|
| 1 | Q16 | 63.5% | +7.2 | 1,234 |
| 2 | R14 | 62.8% | +6.8 | 856 |
| 3 | D4 | 62.1% | +6.5 | 423 |

**How it works**: In an MCTS search, the node with the most visits is usually the best choice.

### 5. Game review

AI automatically marks major mistakes and suggests improvements.

```
Move 42: ❌ Mistake
- Move played: P10
- Win rate change: -15.3%
- AI suggestion: Q12 (keeps a 62% win rate)
- Best variation: Q12 → R13 → Q13 → ...
```

**How it works**: The win rates before and after each move are compared. A drop larger than a threshold (such as 5%) is marked as a mistake.

## Practical uses

### Game analysis

```python
# Analyze a game with the KataGo Analysis Engine
{
  "id": "analysis_1",
  "moves": [["B", "Q16"], ["W", "D4"], ...],
  "rules": "chinese",
  "analyzeTurns": [0, 10, 20, 30, ...]
}
```

### Teaching support

- **Automatic difficulty adjustment**: Matches the AI's strength to the student's level
- **Real-time hints**: Offers hints at key moments
- **Mistake diagnosis**: Automatically recognizes common patterns of error

### Game record research

- **Batch analysis of many games**: Automatically marks every mistake
- **Style analysis**: Compares how different players play
- **Opening research**: Analyzes the strengths and weaknesses of joseki

## Try it online

Want to try Go AI for yourself? These platforms are free to use:

| Platform | Features | Link |
|------|------|------|
| **OGS** | The world's largest free Go platform, with built-in AI analysis | [online-go.com](https://online-go.com/) |
| **AI Sensei** | Professional game review with guided learning | [ai-sensei.com](https://ai-sensei.com/) |
| **KaTrain** | Desktop app for using KataGo offline | [GitHub](https://github.com/sanderland/katrain) |

## Compared with human players

| Ability | Top human players | Go AI |
|------|-------------|---------|
| **Judging the win rate** | Intuitive estimate | Precise to the decimal point |
| **Reading depth** | About 30-50 moves | Hundreds of moves or more |
| **Review speed** | Hours | Instant |
| **Consistency** | Affected by emotions | Fully consistent |
| **Creativity** | Unique to humans | Finds moves humans never considered |
| **Interpreting positions** | Understands "why" | Knows only "what" |

## Further reading

- [Timeline](/en/knowledge/ai-go/overview/timeline/) — Key events from 2006 to 2025
- [Ecosystem map](/en/knowledge/ai-go/overview/landscape/) — A comparison of AI engines, tools and platforms
- [Go AI explained in one article](/en/knowledge/ai-go/how-it-works/) — A closer look at how the technology works
