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
| 依棋型找對局 | 尚未開始。棋譜授權見 ADR 0017「已查證的條件」 |

## 規則

- 名詞以 `CONTEXT.md` 為準，方向以 ADR 0017 為準。
- 棋形由懂棋的人擺，不由 AI 產生。
- 真實故事附來源；AI 整理的內容要經人工核對，註明來源、日期與作者。
- 不寫空話與 AI 腔，`site/scripts/check-content.mjs` 會擋。文字原則見 `design.md` 的「文字」。
- 改完在 `site/` 執行 `pnpm build` 確認通過。
- 需要新欄位、新功能或版面調整：開標題加「[網站]」的 Issue，不直接改程式。
- 只改新站內容時，commit 訊息加 `[skip ci]`。
