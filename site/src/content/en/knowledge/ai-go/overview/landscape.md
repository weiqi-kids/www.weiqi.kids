---
title: "The Go AI Ecosystem"
description: "An overview of the Go AI ecosystem: AI engines, GUI tools and learning platforms compared"
path: "/en/knowledge/ai-go/overview/landscape/"
kind: "knowledge"
order: 3
datePublished: "2026-02-21"
dateModified: "2026-12-23"
---

Go AI is a whole ecosystem of engines, GUI tools and platforms. This article will help you understand the options and find the tools that suit you best.

<p class="key-answer" data-question="What tools make up the Go AI ecosystem?">The Go AI ecosystem includes open-source engines (KataGo, the strongest and most complete, as well as Leela Zero and ELF OpenGo) and commercial engines (such as Tencent's Fine Art, Japan's Zen, and Golaxy), together with GUI tools such as KaTrain and online learning platforms. For most users, KataGo with KaTrain is the first choice.</p>

## AI engines compared

### Open-source AI

| AI | Developer | License | Features | Best for |
|----|-------|------|------|---------|
| **KataGo** | David Wu | MIT | Strongest, most complete, continuously updated | Everything |
| **Leela Zero** | Gian-Carlo Pascutto | GPL | AlphaGo Zero reproduction, stable | Learning, research |
| **ELF OpenGo** | Facebook | BSD | Developed by Meta, trainable | Research |
| **SAI** | Francesco Morandin, Gianluca Amato and others | GPL | Fork of Leela Zero, supports multiple komi values | Research |

### Commercial AI

| AI | Developer | Region | Features |
|----|-------|------|------|
| **Fine Art** | Tencent | China | Used to train the Chinese national team |
| **Zen** | Yoji Ojima | Japan | Long-established commercial AI |
| **Golaxy** | Golaxy | China | Commercial platform |
| **LeelaZero (Korean version)** | Korea Baduk Association | South Korea | Used for training in South Korea |

### Which should you choose?

```
You are...

An engineer/developer → KataGo (strongest, open source, complete API)
A researcher → KataGo or ELF OpenGo (trainable)
A general user → KataGo + KaTrain (friendly interface)
A professional player → Your Go association's official AI
```

## GUI tools

AI engines usually offer only a command-line interface, so you need a GUI tool to go with them.

### Recommended tools

| Tool | Type | Platform | Features | Link |
|------|------|------|------|------|
| **KaTrain** | Teaching and analysis | Win/Mac/Linux | Top recommendation, real-time analysis, geared toward teaching | [GitHub](https://github.com/sanderland/katrain) |
| **Lizzie** | Professional analysis | Win/Mac/Linux | Powerful, with full visualization | [GitHub](https://github.com/featurecat/lizzie) |
| **Sabaki** | Game record management | Win/Mac/Linux | Lightweight, attractive, GTP support | [sabaki.yichuanshen.de](https://sabaki.yichuanshen.de/) |
| **GoReviewPartner** | Batch analysis | Win/Mac/Linux | Analyzes large numbers of games | [GitHub](https://github.com/pnprog/goreviewpartner) |

### Tools compared

| Feature | KaTrain | Lizzie | Sabaki |
|------|---------|--------|--------|
| **Real-time analysis** | ✅ Excellent | ✅ Excellent | ⚠️ Needs setup |
| **Teaching mode** | ✅ Yes | ❌ No | ❌ No |
| **Game record management** | ⚠️ Basic | ⚠️ Basic | ✅ Excellent |
| **Customization** | ✅ High | ✅ High | ✅ High |
| **Learning curve** | Low | Medium | Low |

## Online platforms

### Playing platforms

| Platform | Region | Users | AI analysis | Features |
|------|------|--------|---------|------|
| **OGS** | Global | International | ✅ Built in | Free, open source, full-featured |
| **Fox Weiqi** | China | Chinese-speaking | ✅ Yes | Many professional players, high level |
| **Yicheng Weiqi** | China | Chinese-speaking | ✅ Yes | Long-established platform |
| **KGS** | Global | International | ❌ No | Long-established, active community |
| **Pandanet IGS** | Japan | International | ❌ No | Run by the company Pandanet |

### Analysis platforms

| Platform | Features | Price | Link |
|------|------|------|------|
| **AI Sensei** | Guided review, detailed analysis | Free/paid | [ai-sensei.com](https://ai-sensei.com/) |
| **Fox Weiqi** | The analysis features of Fox Weiqi | Partly paid | [foxwq.com](https://www.foxwq.com/) |

## Technical architecture

```mermaid
flowchart TB
    subgraph UI["User interface layer"]
        KT["KaTrain"]
        LZ["Lizzie"]
        SB["Sabaki"]
    end

    subgraph Engine["AI engine layer"]
        subgraph KataGo["AI engine (KataGo)"]
            NN["Neural network model<br/>(.bin.gz)"]
            MCTS["MCTS search engine"]
        end
    end

    subgraph HW["Hardware layer"]
        GPU["GPU (NVIDIA/AMD)"]
        CPU["CPU (multi-core)"]
    end

    KT -->|JSON analysis engine| KataGo
    LZ -->|GTP protocol| KataGo
    SB -->|GTP protocol| KataGo
    KataGo -->|CUDA / OpenCL| GPU
    KataGo -->|Eigen| CPU
```

## Choosing a KataGo model

KataGo offers several models. Choose one based on your hardware and needs:

| Model | File size | Strength | Speed | Suitable hardware |
|------|---------|------|------|---------|
| **b10c128** | ~20 MB | Medium | Fastest | Low-end hardware, quick tests |
| **b18c384** | ~98 MB | Very strong | Medium | Mid-range GPU |
| **b40c256** | ~174 MB | Strong | Medium | High-end GPU |
| **b60c320** | ~404 MB | Very strong | Slow | Top-tier GPU |

**Recommendations**:
- **General use**: b18c384 (balanced)
- **Quick analysis**: b10c128
- **Highest quality**: b28c512 or a newer series, which are stronger than b60c320; see the [official list](https://katagotraining.org/networks/) for the strongest model at present

## Related links

### Official resources

| Resource | Link |
|------|------|
| KataGo GitHub | [github.com/lightvector/KataGo](https://github.com/lightvector/KataGo) |
| KataGo model downloads | [katagotraining.org](https://katagotraining.org/) |
| KataGo Discord | [Discord](https://discord.gg/bqkZAz3) |

### Learning resources

| Resource | Description |
|------|------|
| [Sensei's Library](https://senseis.xmp.net/) | An encyclopedia of Go |
| [Go Forum](https://forums.online-go.com/) | The OGS forum |
| [r/baduk](https://www.reddit.com/r/baduk/) | The Go community on Reddit |

## Further reading

- [Run your first Go AI in 30 minutes](/en/knowledge/ai-go/kata-go/hands-on/) — Install KataGo yourself
- [Go AI explained in one article](/en/knowledge/ai-go/how-it-works/) — A closer look at how the technology works
- [Integrate it into your project](/en/knowledge/ai-go/kata-go/hands-on/integration/) — A guide to using the API
