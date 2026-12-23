-- 一手棋經協會管理員核可才公開（站主 2026-12-23）。作者改過就要重新核可。
ALTER TABLE move_notes ADD COLUMN approved_at TEXT;
ALTER TABLE move_notes ADD COLUMN approved_by TEXT;
