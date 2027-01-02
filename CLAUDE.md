# Weiqi.Kids 專案指南

台灣好棋寶寶協會官網（https://www.weiqi.kids/）。主角是「這一手的道理」與擺棋直播（ADR 0017），另有協會、好棋寶寶棋聚、AI 共學營與公開知識。繁體中文為主，保留英文（ADR 0016）。

## 先確認這個 session 負責哪一邊

| 工作 | 先讀 |
|---|---|
| 網站優化：版面、手機、速度、SEO、功能維修、部署、切換 | `docs/agents/website.md`、`docs/agents/design.md`、`docs/agents/design-kit.md` |
| 內容經營：故事、棋形、棋譜與找對局、文章、投稿審核、共學營成果 | `docs/agents/content.md` |

站主沒有指定時，依任務內容判斷。兩邊用 GitHub Issue 交接，不互相代做。

## 現況

- **新站** `site/`：Astro 7，部署在 Cloudflare（帳戶 `weiqi.kids`）。**2026-12-27 起是正式官網**（Worker `weiqi-kids`，`pnpm deploy:production`）；測試站是 `weiqi-kids-staging`（`pnpm run deploy`）。先上測試站檢查，再上正式站。**`site/` 推上 main 就會自動上線**：主機每 10 分鐘檢查一次，測試都過才上測試站，逐頁核對後再上正式站，不用再手動部署；沒過就不上線。兩邊的資料庫各自獨立，資料庫變更兩邊都要套用，套用前不會自動上線。
- **舊站**：repo 根目錄的 Docusaurus，已由新站取代，GitHub Pages 保留供回退，不再更新內容。回退方法見 `docs/agents/legacy-site.md`。
- 進度：`revamp/STATUS.md`。名詞與產品規則：`CONTEXT.md`。架構決策：`docs/adr/`。規格入口：`revamp/README.md`。

## 站主的要求

1. 整體規劃、一次做完，不要做一塊問一塊。
2. 要問的事用選項，附上建議。只問方向、風格、上線、花錢。
3. 網址單獨一行。回報簡短：做了什麼、還剩什麼。沒做完直接說。
4. 正式網域已於 2026-12-27 切換；要退回舊站，先問站主。
5. 講解棋的勢力、厚薄、一手棋的作用，一律用實際對局的勢力範圍圖，照 `docs/agents/influence-sop.md` 做，不用簡化的示意棋子。

## 新站目錄

```
site/
├── src/
│   ├── content/        # 內容集合：pages（中文）、en（英文，路徑與中文相同）、gatherings、news、teachers
│   ├── data/           # 處境、故事、組織資訊、選單
│   ├── pages/          # 路由（/moves、/live、/association、/gatherings、/camp、/knowledge、/account、/admin、/en…）
│   ├── server/         # 帳號、直播、投稿、共學營等伺服器邏輯
│   ├── components/     # Astro 元件；D3 圖表為 React island
│   ├── layouts/
│   ├── styles/         # 只允許 variables.css、global.css
│   └── worker.ts       # Worker 入口：MCP、直播 WebSocket、排程
├── public/             # 靜態檔、_redirects（建置時產生）
├── scripts/            # 設計／內容守門、轉址產生器
├── migrations/         # D1 資料庫變更（部署前先套用到 staging）
└── wrangler.jsonc
```

## 指令（在 `site/`）

```bash
pnpm dev             # 開發伺服器
pnpm build           # 守門檢查 + 產生轉址 + 建置 + 站內連結檢查
pnpm test            # 單元測試
npx astro check      # 型別檢查
pnpm run deploy      # 部署到 staging
pnpm deploy:production # 部署到正式官網
```

`wrangler d1` 指令要加 `-c wrangler.jsonc`。部署後幾秒內新舊版本會混著回應，等穩定再驗證。

## 新站程式規範（build 自動檢查，違規即失敗）

1. 字級只用 `var(--text-*)`，最小 18px，不寫 px 字級。
2. 顏色只寫在 `src/styles/variables.css`（OKLCH，hex fallback）。
3. 不用 `!important`。
4. 不用外部 CDN（字型、JS 都自託管）。
5. `src/` 下的 CSS 檔只允許 `styles/variables.css`、`styles/global.css`；元件樣式寫 scoped `<style>`。
6. 內容去 AI 腔（`scripts/check-content.mjs`）。

## 回報完成前

### 1. 連結

- 新增／修改的內部與外部連結都正常，無 404。
- 舊網址轉址（`site/public/_redirects`）涵蓋被改動的頁面。

### 2. SEO／AEO（新站，依 `CONTEXT.md` 的 SEO 共識）

- `<title>` ≤ 60 字、`meta description` ≤ 155 字、canonical、OG、`twitter:card`。
- 結構化資料依頁面類型：協會頁 `Organization`，成員／講師 `Person`，棋聚 `Event`，課程 `Course`，知識文章 `Article`，每頁 `BreadcrumbList`。不把棋聚標成 `Course`。
- 有常見問題的頁面加 `FAQPage`；有步驟教學加 `HowTo`。
- 重要事實必須是頁面上的可讀文字，不能只放在 JSON-LD 或圖片。
- 課程頁寫出團費、資格、1 堂主題教學（線上或實體）＋3 堂實作、期間；棋聚頁寫出日期、地點、形式、報名方式。
- 登入後頁面、論壇、管理區 `noindex`，不進 sitemap。

### 3. 內容

- 列出預計修改的檔案，逐一確認已更新。
- 不出現舊站的「免費」「無會員費」說法。
- AI 協助整理的內容要經人工核對並註明來源、日期與作者。（**例外，用戶 2026-12-28 決定**：2027-02-01 起，知識文章 `site/src/content/pages/knowledge/` 的標題、描述、站內連結與正文可由每週自動改站直接修改並上線，不逐篇人工核對；新增或修改的事實要附來源，檢查沒過不上線。其他內容照原規定。）

### 4. 畫面（動到版面時）

- 依 `docs/agents/design.md`「交出去之前」檢查手機、平板、電腦整頁。

### 5. Git

- 只提交自己改的檔案；`analytics/` 是自動收集的數據，不要一起提交。
- 已 commit、已 push。沒動舊站時訊息加 `[skip ci]`，推送後確認沒有觸發正式部署。
- Commit 訊息用繁體中文：`<type>: <簡短描述>`，type 為 `fix`、`feat`、`docs`、`chore`。

### 6. 原始任務

- 每一步都已執行，沒有「之後再處理」的項目。

## 從 Slack 收到指令

先理解意圖，說明會影響哪些檔案，再修改、部署、驗證線上結果。指令模糊時列出理解，確認後才執行。

## 其他工具文件

- 工程技能（Matt Pocock，Codex 呼叫方式）：`docs/agents/skills.md`
- Issue：`docs/agents/issue-tracker.md`；標籤：`docs/agents/triage-labels.md`
- 探索程式碼前的領域文件：`docs/agents/domain.md`
- 找對局的棋譜自動更新：`docs/agents/game-feed.md`
- 流量數據：`docs/agents/traffic.md`
- AI 共學營接手開發：`revamp/2026-10-11-camp-dev-plan.md`
