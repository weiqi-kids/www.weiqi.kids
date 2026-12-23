-- 一手棋支援西洋棋（ADR 0017）。moves：圍棋為 [[x, y, 顏色]]，西洋棋為 ["e2e4", "e7e8q"]。
ALTER TABLE move_notes ADD COLUMN game TEXT NOT NULL DEFAULT 'go' CHECK (game IN ('go', 'chess'));
ALTER TABLE move_notes ADD COLUMN start TEXT NOT NULL DEFAULT ''; -- 西洋棋的起始局面（FEN），空白為開局
