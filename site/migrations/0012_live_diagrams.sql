-- 直播留言可以附一張棋盤：變化圖或大家選點的結果（JSON，格式見 src/lib/board-games.ts 的 Diagram）。
ALTER TABLE live_messages ADD COLUMN board TEXT NOT NULL DEFAULT '';
