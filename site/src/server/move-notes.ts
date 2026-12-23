import { db, audit } from './db';
import { newId, nowIso } from './crypto';
import type { Account } from './types';
import type { GameId } from '../lib/board-games';

export interface MoveNote {
  id: string; author_id: string; game: GameId; start: string; situation: string; moves: string; key_index: number;
  principle: string; explanation: string; keywords: string; status: 'draft' | 'submitted'; updated_at: string; approved_at: string | null;
}
export type NoteFields = Pick<MoveNote, 'game' | 'start' | 'situation' | 'moves' | 'key_index' | 'principle' | 'explanation' | 'keywords' | 'status'>;

export const myNotes = async (accountId: string) =>
  (await db().prepare('SELECT * FROM move_notes WHERE author_id = ? ORDER BY updated_at DESC').bind(accountId).all<MoveNote>()).results;

// 管理員看得到大家送出的，看不到別人的草稿。
export const submittedNotes = async () =>
  (await db().prepare("SELECT n.*, a.display_name AS author FROM move_notes n JOIN accounts a ON a.id = n.author_id WHERE n.status = 'submitted' ORDER BY n.updated_at DESC LIMIT 200").all<MoveNote & { author: string }>()).results;

export async function readableNote(id: string, me: Account) {
  const n = await db().prepare('SELECT * FROM move_notes WHERE id = ?').bind(id).first<MoveNote>();
  return n && (n.author_id === me.id || (me.is_admin === 1 && n.status === 'submitted')) ? n : null;
}

// 公開頁用：這一訣每個棋種最近核可的一手棋，圍棋在前。
export const approvedNotes = async (rule: string) =>
  (await db().prepare(`SELECT * FROM (
      SELECT n.*, a.display_name AS author, ROW_NUMBER() OVER (PARTITION BY n.game ORDER BY n.approved_at DESC) AS nth
      FROM move_notes n JOIN accounts a ON a.id = n.author_id
      WHERE n.principle = ? AND n.status = 'submitted' AND n.approved_at IS NOT NULL
    ) WHERE nth = 1 ORDER BY game DESC`).bind(rule).all<MoveNote & { author: string }>()).results;

// 管理員核可或取消公開。updatedAt 要和管理員看到的版本一致，避免核可到作者剛改過的內容。
export async function reviewNote(admin: Account, id: string, approve: boolean, updatedAt: string) {
  if (admin.is_admin !== 1) return false;
  const r = await db().prepare("UPDATE move_notes SET approved_at = ?, approved_by = ? WHERE id = ? AND status = 'submitted' AND updated_at = ?")
    .bind(approve ? nowIso() : null, approve ? admin.id : null, id, updatedAt).run();
  if (!r.meta.changes) return false;
  await audit(admin.id, approve ? 'move.approve' : 'move.unapprove', id);
  return true;
}

// 只有作者能改；回傳編號，不是作者則回傳 null。
export async function saveNote(me: Account, id: string | null, f: NoteFields): Promise<string | null> {
  const values = [f.game, f.start, f.situation, f.moves, f.key_index, f.principle, f.explanation, f.keywords, f.status, nowIso()];
  if (id) {
    const r = await db().prepare('UPDATE move_notes SET game = ?, start = ?, situation = ?, moves = ?, key_index = ?, principle = ?, explanation = ?, keywords = ?, status = ?, updated_at = ?, approved_at = NULL, approved_by = NULL WHERE id = ? AND author_id = ?')
      .bind(...values, id, me.id).run();
    if (!r.meta.changes) return null;
  } else {
    id = newId();
    await db().prepare('INSERT INTO move_notes (game, start, situation, moves, key_index, principle, explanation, keywords, status, updated_at, id, author_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)')
      .bind(...values, id, me.id).run();
  }
  await audit(me.id, f.status === 'submitted' ? 'move.submit' : 'move.save', id);
  return id;
}
