-- 會員投稿的故事、直播間、成年聲明與禁言（ADR 0017）。
ALTER TABLE accounts ADD COLUMN adult_declared_at TEXT;
ALTER TABLE accounts ADD COLUMN muted_at TEXT;          -- 全站禁言，由管理員設定

CREATE TABLE member_stories (
  id TEXT PRIMARY KEY,
  author_id TEXT NOT NULL REFERENCES accounts(id),
  rule TEXT NOT NULL,                    -- 十訣之一
  title TEXT NOT NULL,
  body TEXT NOT NULL,
  source_name TEXT NOT NULL DEFAULT '',  -- 空白代表親身經歷
  source_url TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected', 'withdrawn')),
  review_note TEXT NOT NULL DEFAULT '',
  vectors TEXT,                          -- 核可時算好的搜尋向量（JSON，兩個）
  reviewed_by TEXT,
  reviewed_at TEXT,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
  updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX member_stories_status ON member_stories (status, rule);

CREATE TABLE live_rooms (
  id TEXT PRIMARY KEY,
  host_id TEXT NOT NULL REFERENCES accounts(id),
  title TEXT NOT NULL,
  game TEXT NOT NULL CHECK (game IN ('go', 'chess')),
  video_id TEXT NOT NULL DEFAULT '',
  voice INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'live' CHECK (status IN ('live', 'ended', 'removed')),
  moves TEXT NOT NULL DEFAULT '[]',      -- 結束時存下，供回看
  start TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
  ended_at TEXT
);
CREATE INDEX live_rooms_status ON live_rooms (status, created_at);
CREATE TABLE live_messages (
  id TEXT PRIMARY KEY,
  room_id TEXT NOT NULL REFERENCES live_rooms(id),
  account_id TEXT NOT NULL REFERENCES accounts(id),
  body TEXT NOT NULL,
  hidden_by TEXT,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX live_messages_room ON live_messages (room_id, created_at);
CREATE TABLE live_mutes (
  room_id TEXT NOT NULL, account_id TEXT NOT NULL, by_id TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
  PRIMARY KEY (room_id, account_id)
);
CREATE TABLE live_reports (
  id TEXT PRIMARY KEY,
  room_id TEXT NOT NULL REFERENCES live_rooms(id),
  message_id TEXT,                       -- 空白代表檢舉整個直播（例如語音、影片）
  reporter_id TEXT NOT NULL,
  reason TEXT NOT NULL,
  resolved_by TEXT, resolved_at TEXT, resolution TEXT,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
