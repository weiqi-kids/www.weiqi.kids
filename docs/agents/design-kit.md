# 長卷版面的零件

站主 2026-12-23 選定「繪本長卷」：整頁像一幅連續的畫，狐狸和狸貓沿路帶著讀者往下走。首頁 `site/src/pages/index.astro` 是標準範例，做其他頁前先看它的程式和畫面。

## 零件

| 零件 | 用途 |
|---|---|
| `<BaseLayout wide>` | 滿版頁。段落用 `<Land>` 排；不加 `wide` 就是置中的一般頁 |
| `<AppLayout full>` | 單一螢幕的操作畫面（直播間）：不放頁首、選單、頁尾，整頁不捲動，功能放在分頁裡 |
| `<AppLayout>` | 登入後的操作頁：手機沒有頁首和頁尾，只有「← 上一層」和底部選單。**內容放在一個畫面內**（站主 2026-12-25、12-27）：清單一列一項直接寫狀態，次要的收進 `<details>` 或另一頁，長表單分步驟（範例：`account/index`、`account/moves/[id]`） |
| `<BaseLayout tool>` | 以棋盤操作為主的頁面：手機上收起頁首與麵包屑，棋盤和按鈕放進同一個畫面 |
| `<Land tone shape first bleed id>` | 一段滿版地面。tone：`paper`、`earth`、`meadow`、`night`；上緣自動是山坡；頁面第一段加 `first` |
| `<Trail to="left|right">` | 黑白棋子排成的小路，連接上下兩段。一頁最多用在最需要引導的地方 |
| `<Art src width height alt sizes eager>` | 插畫與照片，自動帶手機小圖（檔名 `-s.webp`，由 `scripts/make-small-images.py` 產生） |
| `<Phrases text>` | 標題，換行只斷在標點後 |
| `<PageHead title lead art alt>` | 內頁開頭：大標題配大圖，`slot` 可放按鈕 |
| `.pair`、`.pair.flip`、`.pair.even` | 圖文並排，左右互換 |
| `.strip` | 左右滑的一排 |
| `.index` | 一行一項的目錄，用線分開，取代方塊格子 |
| `.btn`、`.btn-ghost`、`.go` | 按鈕、次要按鈕、往下讀的連結 |
| `.display` | 標題字型（霞鶩文楷） |

元件的 class 要從頁面調整時，scoped 樣式寫 `.外層 :global(.名稱)`。

## 插畫（`site/public/media/scroll/`，都已去背）

動作圖：`walk` 900×590、`play` 900×492、`read` 900×659、`think` 887×1421、`wave` 875×1408、`laptop` 900×578、`tell` 900×528、`write` 900×715、`nap`（睡覺，給空狀態用）。
大場景（1400 寬）：`live` 924、`gather` 886、`camp` 932、`library` 953、`house` 936、`gate`。實際尺寸以檔案為準。
處境跨頁：`site/public/media/moves/`。

## 字型與圖片重量

- 新增或改頁面標題後重跑 `python3 scripts/build-font.py <LXGWWenKaiTC-Bold.ttf>`，否則標題會多抓好幾個字型檔。
- 手機一律用 `-s.webp`（`Art` 已處理）。橫滑列的項目加 `content-visibility: auto`，滑到才下載。
- 首頁第一次載入維持在 1 MB 以內，用 3 倍解析度的手機寬度量。

## 棋盤

- 手機上任何棋盤都要整盤看得到，不被底部選單蓋住，直拿橫拿都一樣（站主 2026-12-25）。`.goban` 已限制高度。
- 文章裡用 `. ● ○` 排的棋盤，建置時由 `site/src/lib/remark-boards.mjs` 自動畫成圖，照常用程式碼區塊寫即可。
- 講勢力、厚薄、一手棋的作用，一律用實際對局的勢力範圍圖（`InfluenceBoard`），流程見 `influence-sop.md`。

## 規則

- 相鄰兩段的構圖、地面顏色要不同；一頁最多三種地面。
- 同一頁不重複用同一張圖。
- 不用方塊格子、陰影卡片、圓角、編號加小圖示。
- 手機先排：重要的先出現，多個並列項目改成左右滑或目錄，整頁不要太長。
- 內文字級不小於 18px，淺底深字。`night` 上的連結已自動改色。
- 事實、數字、規則、SEO 結構化資料、`data-question` 都要保留。介面文字可以精簡，不新增口號或沒有根據的內容。
