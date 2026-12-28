# 內容經營 session 的工作範圍

網站放什麼內容、怎麼累積，由這個 session 負責。版面、程式與部署設定由網站優化 session 處理（`website.md`）。

## 負責與檔案位置

| 內容 | 位置 |
|---|---|
| 十個處境與道理 | `site/src/data/principles.json`（英文 `principles-en.json`） |
| 故事庫 | `site/src/data/move-stories.json`，草稿與來源在 `revamp/2026-12-23-story-drafts.json` |
| 會員投稿的故事、一手棋 | 故事在 `/admin/stories/`、一手棋在 `/account/moves/`（管理員登入可見待核可清單）審核，核可才公開 |
| 文章 | `site/src/content/pages/`（中文）、`site/src/content/en/`（英文，路徑相同） |
| 棋聚、消息、老師影片 | `site/src/content/gatherings/`、`news/`、`teachers/` |
| 共學營成果 | 講師經好棋寶寶 MCP 上架（ADR 0015） |
| 找對局的棋譜資料庫 | 功能已完成（`/moves/find/`），這邊只負責選棋譜與匯入，見下方「匯入棋譜」 |

## 匯入棋譜

在 `site/` 執行。圍棋讀 `.sgf`、`.sgfs`（19 路），西洋棋讀 `.pgn`，可以給檔案或資料夾。

```bash
pnpm games:import --id <代號> --game go --name "<頁面顯示的名稱>" --license <授權> \
  --license-url <網址> --url <來源網址> --remote <檔案或資料夾…>
pnpm games:import --list --remote            # 看現在有哪些
pnpm games:import --remove <代號> --remote   # 移除一批
```

- 同一個 `--id` 再跑一次就是整批換掉。不同來源用不同 `--id`，會一起搜尋。匯入後最慢 1 分鐘生效，不必重新部署。
- 其他選項寫在 `site/scripts/import-games.mjs` 開頭：`--no-names`（不存棋手名字）、`--no-setup`、`--min`、`--limit`、`--encoding gb18030`。
- 匯入前確認授權允許再散布，見 ADR 0017「已查證的條件」。名稱、授權和來源會顯示在頁面上。
- 正式站切換後用 `--bucket` 指定正式的檔案空間。
- 圍棋與西洋棋的棋譜都會自動更新，不用手動匯入，見 `game-feed.md`。上面的指令用於其他來源。

## 規則

- 名詞以 `CONTEXT.md` 為準，方向以 ADR 0017 為準。
- 棋形由懂棋的人擺，不由 AI 產生。
- **講勢力、厚薄、一手棋的作用，一律照 `influence-sop.md` 做勢力範圍圖**，不用簡化的示意棋子。
- 真實故事附來源；AI 整理的內容要經人工核對，註明來源、日期與作者。（**例外，用戶 2026-12-28 決定**：2027-02-01 起，知識文章 `site/src/content/pages/knowledge/` 的標題、描述、站內連結與正文可由每週自動改站直接修改並上線，不逐篇人工核對；新增或修改的事實要附來源，檢查沒過不上線。其他內容照原規定。）
- 不寫空話與 AI 腔，`site/scripts/check-content.mjs` 會擋。文字原則見 `design.md` 的「文字」。
- 改完在 `site/` 執行 `pnpm build` 確認通過。
- 需要新欄位、新功能或版面調整：開標題加「[網站]」的 Issue，不直接改程式。
- 只改新站內容時，commit 訊息加 `[skip ci]`。
