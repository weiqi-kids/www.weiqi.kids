# 外部搜尋趨勢自動優化 brief｜weiqi.kids｜2027-01-01

> 這份 brief 只回答「現在值得查證哪個題材」。趨勢詞不是法規依據，也不代表核准功效、產品推薦或個人適用性。

## 來源狀態
- Google Trends：正常（10 筆）｜https://trends.google.com/trending/rss?geo=TW
- Bing Webmaster：正常（100 筆）｜https://www.weiqi.kids/
- GSC 本站交叉證據：17 條目（2026-12-22..2026-12-28）

## 可進入自動內容優化佇列
### 1. 圍棋ai（分數 60｜refresh-existing-page）
- 訊號：／上升｜來源：本站搜尋。
- 對應頁面：[用 AI 學棋](https://www.weiqi.kids/knowledge/ai/learning-with-ai/)。
- 為什麼進佇列：本站 Google 搜尋位置正在上升或剛出現；對應既有頁面「用 AI 學棋」。
- 安全自動化範圍：site/src/content/pages/knowledge/ai/learning-with-ai.md；只調整閱讀動線、入口或不含法規事實的文案。
- 來源查證：人名、職稱、賽事成績與 AI 技術細節（站規鐵則 2：先查證權威來源）；未找到官方來源就不寫，自動流程直接跳過。
### 2. katago 下載（分數 56｜refresh-existing-page）
- 訊號：／上升｜來源：本站搜尋。
- 對應頁面：[KataGo 下載與安裝](https://www.weiqi.kids/knowledge/ai-go/kata-go/hands-on/setup/)。
- 為什麼進佇列：本站 Google 搜尋位置正在上升或剛出現；對應既有頁面「KataGo 下載與安裝」。
- 安全自動化範圍：site/src/content/pages/knowledge/ai-go/kata-go/hands-on/setup.md；只調整閱讀動線、入口或不含法規事實的文案。
- 來源查證：人名、職稱、賽事成績與 AI 技術細節（站規鐵則 2：先查證權威來源）；未找到官方來源就不寫，自動流程直接跳過。

## 需要人工審核或暫不自動化的相關題材
無。

## 執行規則
- 符合 article-create-and-publish 的候選可由大腦建立獨立文章並自動發布；來源、內容與 build gate 任一失敗就不發布。
- 不得把熱門詞改寫成產品推薦或功效承諾。
- i18n/**、docs/**、src/**、static/**、site/src/content/pages/knowledge/ai-go/history/**、site/src/content/pages/knowledge/go/history/**、site/src/content/pages/knowledge/ai/industry/**、site/src/content/pages/knowledge/ai-go/alphago/key-matches.mdx 不在趨勢流程的自動化寫入範圍。
- 每次改動仍須通過站台既有 claims、copy、typecheck、test 與 build gates。
