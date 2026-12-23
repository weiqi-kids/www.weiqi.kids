-- 懂棋的人替關鍵的一手寫道理與關鍵字（ADR 0017）。
CREATE TABLE move_notes (
  id TEXT PRIMARY KEY,
  author_id TEXT NOT NULL REFERENCES accounts(id),
  situation TEXT NOT NULL,               -- 對應的處境，第一人稱一句話
  moves TEXT NOT NULL,                   -- JSON：[[x, y, 顏色]]，0 起算，1 黑 2 白
  key_index INTEGER NOT NULL,            -- 關鍵的是第幾手（1 起算）
  principle TEXT NOT NULL,               -- 道理的名字，例如「逢危須棄」
  explanation TEXT NOT NULL DEFAULT '',
  keywords TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'submitted')),
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
  updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX move_notes_author ON move_notes (author_id, updated_at);
