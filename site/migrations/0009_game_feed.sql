-- 找對局的棋譜自動更新：每一天的檔案一列，排程據此知道哪天做過、哪天要補。
CREATE TABLE game_feeds (
  id TEXT PRIMARY KEY,
  enabled INTEGER NOT NULL DEFAULT 1,    -- 0 為暫停自動更新
  public INTEGER NOT NULL DEFAULT 0,     -- 0 只有管理員看得到，確認可以公開後再打開
  checked_at TEXT,                       -- 上次讀官方目錄的時間
  check_error TEXT NOT NULL DEFAULT ''
);
CREATE TABLE game_feed_days (
  feed TEXT NOT NULL REFERENCES game_feeds(id),
  day TEXT NOT NULL,                     -- YYYYMMDD
  status TEXT NOT NULL CHECK (status IN ('ready', 'failed')),
  games INTEGER NOT NULL DEFAULT 0,
  skipped INTEGER NOT NULL DEFAULT 0,
  attempts INTEGER NOT NULL DEFAULT 0,
  error TEXT NOT NULL DEFAULT '',
  updated_at TEXT NOT NULL,
  PRIMARY KEY (feed, day)
);
INSERT INTO game_feeds (id) VALUES ('kata1');
