---
title: "KataGo 的關鍵創新"
description: "KataGo 如何以約 50 倍的訓練效率超越 ELF OpenGo"
path: "/knowledge/ai-go/how-it-works/katago-innovations/"
kind: "knowledge"
order: 3
datePublished: "2026-02-21"
dateModified: "2026-12-23"
legacySource: "docs/tech/how-it-works/katago-innovations.md"
hero: "katago-innovations"
heroAlt: "狐狸與狸貓吉祥物站在兩旁，畫面中列出「30 GPU × 19 天」、「效率 50 倍」、「Policy 下一步」、「Value 勝率」、「Score 目數」、「Ownership 領地」"
heroCaption: "KataGo 以 30 GPU 19 天換得 50 倍效率"
---

KataGo 是 David Wu 於 2019 年發表的開源圍棋 AI，以更少的資源達到更強的棋力。本文將深入解析其技術創新。

<p class="key-answer" data-question="KataGo 相對 AlphaGo 有哪些創新？">KataGo 相對 AlphaGo 的關鍵創新在於完全開源（MIT 授權）、以不到 30 GPU、19 天的高效訓練超越 ELF OpenGo，並額外輸出目數、領地與多規則支援，使訓練效率與功能都大幅提升。</p>

## 為什麼需要 KataGo？

### AlphaGo 的問題

| 問題 | 說明 |
|------|------|
| **閉源** | DeepMind 從未公開 AlphaGo 的程式碼 |
| **資源需求** | 後續的 AlphaZero 動用 5000 個 TPU 進行訓練 |
| **無法重現** | 普通開發者無法自行訓練 |
| **功能有限** | 只輸出策略和勝率 |

### KataGo 的解決方案

| 特點 | 說明 |
|------|------|
| **完全開源** | MIT 授權，程式碼公開 |
| **高效訓練** | 不到 30 GPU × 19 天 = 超越 ELF OpenGo |
| **功能豐富** | 勝率、目數、領地、多規則支援 |
| **持續更新** | 社群分散式訓練持續改進 |

---

## 50 倍效率提升的秘密

### 效率對比

| 系統 | 訓練資源 | 達到棋力 |
|------|---------|---------|
| AlphaGo Zero | 自我對弈訓練 3 天（對弈時用 4 TPU） | 超越 AlphaGo |
| ELF OpenGo | 2000 GPU × 約 2 週 | 頂尖水準 |
| Leela Zero | 社群分散式，歷時多年 | 後期版本超越 ELF OpenGo |
| KataGo | 不到 30 GPU × 19 天 | 超越 ELF OpenGo |

**效率提升**：約 **50 倍**（相對於 ELF OpenGo）；與 Leela Zero 相比，論文估計約 10 倍

### 關鍵創新總覽

| 創新 | 效果 |
|------|------|
| 整合式多頭網路 | 減少計算量，增加輸出資訊 |
| 輔助訓練目標 | 加速學習，提升局面理解 |
| Playout Cap 隨機化 | 同樣算力下完更多盤棋，改善 Value 訓練 |
| 全局池化 | 更好的全局判斷 |
| 動態批次推理 | 提升 GPU 利用率（AlphaGo Zero 也採用批次推理） |

---

## 創新 1：整合式多頭網路

### 與 AlphaGo Zero 的差異

**AlphaGo Zero**：
```
輸入 → 共享卷積層 → Policy Head
                  → Value Head
```

**KataGo**：
```
輸入 → 共享卷積層 → Policy Head
                  → Value Head
                  → Score Head（目數）
                  → Ownership Head（領地）
```

### 多頭網路架構

```mermaid
flowchart TB
    A["棋盤輸入<br/>（19×19×22）"] --> B["初始卷積"]
    B --> C["殘差塔<br/>（20-60 個殘差塊）<br/>+ 全局池化"]
    C --> P["Policy Head"]
    C --> V["Value Head"]
    C --> S["Score Head"]
    C --> O["Ownership Head"]
    C --> X["其他輔助 Heads"]
    P --> P1["362 機率<br/>（361 點 + Pass）"]
    V --> V1["勝率<br/>(-1~+1)"]
    S --> S1["目數差<br/>(目)"]
    O --> O1["361 歸屬機率"]
    X --> X1["各種輔助預測"]
```

**動畫對應**：
- 🎬 E3：雙頭網路 ↔ 多任務學習
- 🎬 E11：殘差塔 ↔ 多級處理
- 🎬 D12：殘差連接 ↔ 電路並聯

### 多頭輸出的價值

| 輸出頭 | 功能 | 應用 |
|--------|------|------|
| **Policy** | 下一步的機率分布 | 引導 MCTS 搜索 |
| **Value** | 勝率預測 | 評估局面 |
| **Score** | 目數預測 | 細微形勢判斷 |
| **Ownership** | 領地預測 | 視覺化分析 |

---

## 創新 2：輔助訓練目標

### 傳統方法的問題

AlphaGo Zero 只訓練兩個目標：
- Policy：預測 MCTS 的搜索結果
- Value：預測最終勝負

**問題**：學習信號稀疏，收斂慢。

### KataGo 的解決方案

增加多個輔助訓練目標：

```python
loss = (
    policy_loss +              # 預測搜索結果
    value_loss +               # 預測勝負
    score_loss +               # 預測目數差
    ownership_loss +           # 預測每點歸屬
    auxiliary_loss_1 + ...     # 其他輔助目標
)
```

### 輔助目標列表

| 目標 | 說明 | 效果 |
|------|------|------|
| **Score** | 預測終局目數差 | 更精確的形勢判斷 |
| **Ownership** | 預測每點歸屬 | 更好的局部理解 |
| **Future Position** | 預測未來棋盤狀態 | 更好的推理能力 |
| **TD Lambda** | 多步時序差分 | 更穩定的價值估計 |

**動畫對應**：
- 🎬 J1：策略熵 ↔ 夏農熵
- 🎬 J2：KL 散度 ↔ 相對熵
- 🎬 H7：TD 學習 ↔ 增量估計

---

## 創新 3：Playout Cap 隨機化

### 傳統方法的問題

AlphaGo Zero 訓練時：
- 每手棋都用 **固定次數** 的 MCTS 搜索（1600 次）
- 一整盤棋只產生一個勝負結果，Value 的訓練資料很少
- 搜索次數少，能多下幾盤，對 Value 有利；Policy 卻需要較多次搜索才學得好

### KataGo 的解決方案

**每手棋隨機決定搜索次數**，少數手數做完整搜索，其餘做快速搜索：

```python
def get_playout_cap():
    # 每手棋呼叫一次；25% 做完整搜索，其餘做快速搜索
    if random.random() < 0.25:
        return 600  # 完整搜索，記錄為訓練資料
    return 100      # 快速搜索，不記錄
```

訓練兩天後，這兩個次數逐步提高到 1000 與 200。

### 效果

| 搜索方式 | 作用 |
|---------|---------|
| 快速搜索（100-200） | 很快下完一盤，增加 Value 可學的勝負結果 |
| 完整搜索（600-1000） | 提供高品質的 Policy 訓練目標 |

**結果**：論文的消融實驗估計，這項技巧讓訓練加快約 1.37 倍。

**動畫對應**：
- 🎬 C2：大數法則 ↔ 收斂
- 🎬 K6：SGD 噪聲 ↔ 隨機性
- 🎬 L1：過擬合 ↔ 過度適應

---

## 創新 4：全局池化（Global Pooling）

### 傳統 CNN 的問題

卷積神經網路只看**局部**特徵：
- 3×3 卷積核只看 9 個點
- 即使堆疊很多層，感受野仍有限
- 難以捕捉全局資訊（如整體目數、勢力範圍）

### KataGo 的解決方案

在殘差塊中加入**全局池化**：

```mermaid
flowchart TB
    Input["局部卷積特徵<br/>(19×19×C)"]
    Input --> Conv["繼續卷積"]
    Input --> Pool["全局平均池化"]
    Pool --> Size["(1×1×C)"]
    Size --> FC["全連接層"]
    Conv --> Merge["融合<br/>(concat 或 加法)"]
    FC --> Merge
    Merge --> Output["融合後特徵"]
```

### 實作細節

```python
class GlobalPoolingBlock(nn.Module):
    def forward(self, x):
        # x: (batch, channels, 19, 19)

        # 局部路徑
        local = self.conv(x)

        # 全局路徑
        global_pool = x.mean(dim=[2, 3])  # (batch, channels)
        global_fc = self.fc(global_pool)  # (batch, channels')
        global_broadcast = global_fc.unsqueeze(2).unsqueeze(3)
        global_broadcast = global_broadcast.expand(-1, -1, 19, 19)

        # 融合
        return local + global_broadcast
```

**動畫對應**：
- 🎬 G1：高維表示 ↔ 向量空間
- 🎬 D11：池化 ↔ 降採樣
- 🎬 D14：注意力機制 ↔ 選擇性聚焦

---

## 創新 5：動態批次推理

批次推理和虛擬損失在 AlphaGo Zero 就已使用，KataGo 沿用這套做法。

### MCTS 的瓶頸

MCTS 的搜索過程：
1. 選擇節點
2. **神經網路推理**（最慢）
3. 回傳更新
4. 重複

**問題**：如果一次只推理一個位置，GPU 利用率很低。

### 解決方案：虛擬損失 + 批次處理

```python
class ParallelMCTS:
    def search(self, batch_size=8):
        nodes_to_evaluate = []

        # 同時選擇多個節點
        for _ in range(batch_size):
            node = self.select_with_virtual_loss()
            nodes_to_evaluate.append(node)

        # 批次推理
        states = [n.state for n in nodes_to_evaluate]
        policies, values = self.network.batch_evaluate(states)

        # 回傳更新（移除虛擬損失）
        for node, policy, value in zip(nodes_to_evaluate, policies, values):
            node.backpropagate(value)
            node.remove_virtual_loss()
```

**動畫對應**：
- 🎬 C9：虛擬損失 ↔ 排斥力
- 🎬 E9：分散式訓練 ↔ 並行計算

---

## 技術創新總結

### AlphaGo Zero vs KataGo

| 面向 | AlphaGo Zero | KataGo |
|------|-------------|--------|
| **網路架構** | 2 頭（Policy + Value） | **4+ 頭**（加 Score、Ownership） |
| **全局資訊** | 純卷積 | **全局池化** |
| **搜索次數** | 固定 | **每手隨機化** |
| **訓練目標** | 2 個 | **多個輔助目標** |
| **推理效率** | 批次推理 | 批次推理 |

### 效率提升來源

```
論文消融實驗的加速倍數（相乘約 9.1x）

├── 目數與領地輔助目標        1.65x
├── 全局池化                  1.60x
├── 圍棋專用特徵與優化        1.55x
├── Playout Cap 隨機化        1.37x
├── 輔助 Policy 目標          1.30x
└── 強制探索與 Policy 剪枝    1.25x
```

作者認為 9.1 倍低估了實際效果；與 ELF OpenGo 之間其餘的差距，可能來自基礎設施與實作方式。

---

## 實用功能

### 多規則支援

KataGo 支援多種圍棋規則：

| 規則 | 特點 |
|------|------|
| 中國規則 | 數子法 |
| 日本規則 | 數目法 |
| 韓國規則 | 類似日本 |
| AGA 規則 | 美國規則 |
| Tromp-Taylor | 電腦圍棋常用 |
| New Zealand | 紐西蘭規則 |

### 棋力調整

```json
{
  "maxVisits": 100,      // 降低搜索次數
  "overrideSettings": {
    "humanSLProfile": "rank_5d"  // 模擬人類五段的下法
  }
}
```

`humanSLProfile` 需要搭配人類棋譜模型（以 `-human-model` 載入）才有作用。

### Analysis Engine

KataGo 的 Analysis Engine 提供豐富的 JSON API：

```json
{
  "id": "query1",
  "moves": [["B", "Q16"], ["W", "D4"]],
  "rules": "chinese",
  "analyzeTurns": [0, 1, 2]
}
```

---

## 延伸閱讀

- [概念速查表](/knowledge/interactive/animations/) — 109 個動畫概念
- [30 分鐘跑起第一個圍棋 AI](/knowledge/ai-go/kata-go/hands-on/) — 動手安裝 KataGo
- [KataGo 原始碼導讀](/knowledge/ai-go/technical/source-code/) — 深入程式碼
- [KataGo 訓練機制解析](/knowledge/ai-go/technical/training/) — 自我對弈訓練原理
