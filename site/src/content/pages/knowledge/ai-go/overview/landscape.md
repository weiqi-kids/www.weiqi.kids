---
title: "生態全景圖"
description: "圍棋 AI 生態系統總覽：各種 AI 引擎、GUI 工具、學習平台的比較"
path: "/knowledge/ai-go/overview/landscape/"
kind: "knowledge"
order: 3
datePublished: "2026-02-21"
dateModified: "2026-12-23"
legacySource: "docs/tech/overview/landscape.md"
hero: "ai-go-landscape"
heroAlt: "三欄看板：引擎欄寫 KataGo 與 Leela Zero，GUI 工具欄寫 KaTrain 與 Lizzie，學習平台欄寫線上對弈"
heroCaption: "圍棋 AI 分成引擎、GUI 工具與學習平台三層"
---

圍棋 AI 是由引擎、GUI 工具與平台組成的完整生態系統。這篇文章將幫助你了解各種選擇，找到最適合你的工具。

<p class="key-answer" data-question="圍棋 AI 的生態系統包含哪些工具？">圍棋 AI 生態包含開源引擎（如最強且功能最全的 KataGo、Leela Zero、ELF OpenGo）與商業引擎（如騰訊絕藝、日本天頂、星陣），再搭配 KaTrain 等 GUI 工具與線上學習平台。一般使用者多以 KataGo 搭配 KaTrain 為首選。</p>

## AI 引擎對比

### 開源 AI

| AI | 開發者 | 授權 | 特點 | 適用場景 |
|----|-------|------|------|---------|
| **KataGo** | David Wu | MIT | 最強、功能最全、持續更新 | 所有場景 |
| **Leela Zero** | Gian-Carlo Pascutto | GPL | AlphaGo Zero 復現、穩定 | 學習、研究 |
| **ELF OpenGo** | Facebook | BSD | Meta 開發、可訓練 | 研究 |
| **SAI** | Francesco Morandin、Gianluca Amato 等人 | GPL | Leela Zero 的分支、支援多種貼目 | 研究 |

### 商業 AI

| AI | 開發者 | 地區 | 特點 |
|----|-------|------|------|
| **絕藝 (Fine Art)** | 騰訊 | 中國 | 中國國家隊訓練用 |
| **天頂 (Zen)** | 尾島陽兒 | 日本 | 老牌商業 AI |
| **星陣 (Golaxy)** | 星陣圍棋 | 中國 | 商業平台 |
| **LeelaZero (韓國版)** | 韓國棋院 | 韓國 | 韓國訓練用 |

### 選擇建議

```
你是...

工程師/開發者 → KataGo（最強、開源、API 完整）
研究者 → KataGo 或 ELF OpenGo（可訓練）
一般使用者 → KataGo + KaTrain（介面友善）
職業棋手 → 所屬棋院的官方 AI
```

## GUI 工具

AI 引擎通常只提供命令列介面，需要搭配 GUI 工具使用。

### 推薦工具

| 工具 | 類型 | 平台 | 特點 | 連結 |
|------|------|------|------|------|
| **KaTrain** | 教學分析 | Win/Mac/Linux | 最推薦、即時分析、教學導向 | [GitHub](https://github.com/sanderland/katrain) |
| **Lizzie** | 專業分析 | Win/Mac/Linux | 功能強大、可視化完整 | [GitHub](https://github.com/featurecat/lizzie) |
| **Sabaki** | 棋譜管理 | Win/Mac/Linux | 輕量、美觀、GTP 支援 | [sabaki.yichuanshen.de](https://sabaki.yichuanshen.de/) |
| **GoReviewPartner** | 批次分析 | Win/Mac/Linux | 大量棋譜分析 | [GitHub](https://github.com/pnprog/goreviewpartner) |

### 工具對比

| 功能 | KaTrain | Lizzie | Sabaki |
|------|---------|--------|--------|
| **即時分析** | ✅ 優秀 | ✅ 優秀 | ⚠️ 需設定 |
| **教學模式** | ✅ 有 | ❌ 無 | ❌ 無 |
| **棋譜管理** | ⚠️ 基本 | ⚠️ 基本 | ✅ 優秀 |
| **自訂性** | ✅ 高 | ✅ 高 | ✅ 高 |
| **上手難度** | 低 | 中 | 低 |

## 線上平台

### 對弈平台

| 平台 | 地區 | 使用者 | AI 分析 | 特點 |
|------|------|--------|---------|------|
| **OGS** | 全球 | 國際 | ✅ 內建 | 免費、開源、功能完整 |
| **野狐圍棋** | 中國 | 華語 | ✅ 有 | 職業棋手多、水平高 |
| **弈城圍棋** | 中國 | 華語 | ✅ 有 | 老牌平台 |
| **KGS** | 全球 | 國際 | ❌ 無 | 老牌、社群活躍 |
| **Pandanet IGS** | 日本 | 國際 | ❌ 無 | 由 Pandanet 公司營運 |

### 分析平台

| 平台 | 特點 | 收費 | 連結 |
|------|------|------|------|
| **AI Sensei** | 引導式覆盤、詳細分析 | 免費/付費 | [ai-sensei.com](https://ai-sensei.com/) |
| **Fox Weiqi** | 野狐圍棋的分析功能 | 部分付費 | [foxwq.com](https://www.foxwq.com/) |

## 技術架構圖

```mermaid
flowchart TB
    subgraph UI["使用者介面層"]
        KT["KaTrain"]
        LZ["Lizzie"]
        SB["Sabaki"]
    end

    subgraph Engine["AI 引擎層"]
        subgraph KataGo["AI 引擎（KataGo）"]
            NN["神經網路模型<br/>(.bin.gz)"]
            MCTS["MCTS 搜索引擎"]
        end
    end

    subgraph HW["硬體層"]
        GPU["GPU（NVIDIA/AMD）"]
        CPU["CPU（多核心）"]
    end

    KT -->|JSON 分析引擎| KataGo
    LZ -->|GTP 協議| KataGo
    SB -->|GTP 協議| KataGo
    KataGo -->|CUDA / OpenCL| GPU
    KataGo -->|Eigen| CPU
```

## KataGo 模型選擇

KataGo 提供多種模型，需根據硬體和需求選擇：

| 模型 | 檔案大小 | 棋力 | 速度 | 適用硬體 |
|------|---------|------|------|---------|
| **b10c128** | ~20 MB | 中等 | 最快 | 低階硬體、快速測試 |
| **b18c384** | ~98 MB | 很強 | 中 | 中階 GPU |
| **b40c256** | ~174 MB | 強 | 中 | 高階 GPU |
| **b60c320** | ~404 MB | 很強 | 慢 | 頂級 GPU |

**選擇建議**：
- **一般使用**：b18c384（平衡）
- **快速分析**：b10c128
- **最高品質**：b28c512 或更新的系列，棋力超過 b60c320；目前最強的模型以[官網列表](https://katagotraining.org/networks/)為準

## 相關資源連結

### 官方資源

| 資源 | 連結 |
|------|------|
| KataGo GitHub | [github.com/lightvector/KataGo](https://github.com/lightvector/KataGo) |
| KataGo 模型下載 | [katagotraining.org](https://katagotraining.org/) |
| KataGo Discord | [Discord](https://discord.gg/bqkZAz3) |

### 學習資源

| 資源 | 說明 |
|------|------|
| [Sensei's Library](https://senseis.xmp.net/) | 圍棋百科全書 |
| [Go Forum](https://forums.online-go.com/) | OGS 論壇 |
| [r/baduk](https://www.reddit.com/r/baduk/) | Reddit 圍棋社群 |

## 延伸閱讀

- [30 分鐘跑起第一個圍棋 AI](/knowledge/ai-go/kata-go/hands-on/) — 動手安裝 KataGo
- [一篇文章搞懂圍棋 AI](/knowledge/ai-go/how-it-works/) — 深入了解技術原理
- [整合到你的專案](/knowledge/ai-go/kata-go/hands-on/integration/) — API 使用指南
