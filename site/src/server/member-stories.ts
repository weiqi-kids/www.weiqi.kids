import { db, audit } from './db';
import { newId, nowIso } from './crypto';
import { embed } from './embed';
import { notify, notifyAdmins } from './notify';
import principles from '../data/principles.json';
import type { Account } from './types';

export interface MemberStory {
  id: string; author_id: string; author: string; rule: string; title: string; body: string; source_name: string; source_url: string;
  status: 'pending' | 'approved' | 'rejected' | 'withdrawn'; review_note: string; vectors: string | null; updated_at: string;
}
export type StoryFields = Pick<MemberStory, 'rule' | 'title' | 'body' | 'source_name' | 'source_url'>;
const SELECT = 'SELECT s.*, a.display_name AS author FROM member_stories s JOIN accounts a ON a.id = s.author_id';
const many = async (where: string, ...v: unknown[]) => (await db().prepare(`${SELECT} ${where}`).bind(...v).all<MemberStory>()).results;

export const approvedStories = (rule: string) => many("WHERE s.status = 'approved' AND s.rule = ? ORDER BY s.reviewed_at DESC LIMIT 50", rule);
export const searchableStories = () => many("WHERE s.status = 'approved' AND s.vectors IS NOT NULL ORDER BY s.reviewed_at DESC LIMIT 200");
export const myStories = (me: Account) => many('WHERE s.author_id = ? ORDER BY s.updated_at DESC', me.id);
export const storiesByStatus = (status: string) => many('WHERE s.status = ? ORDER BY s.updated_at DESC LIMIT 100', status);
export const storyById = (id: string) => db().prepare(`${SELECT} WHERE s.id = ?`).bind(id).first<MemberStory>();

export function storyError(f: StoryFields): string | null {
  if (!principles.some((p) => p.rule === f.rule)) return '請選一個處境。';
  if (!f.title || f.body.length < 30) return '標題要寫，故事至少 30 個字。';
  if (Boolean(f.source_name) !== Boolean(f.source_url)) return '來源的名稱和網址要一起寫；自己的經歷兩格都空著。';
  if (f.source_url && !/^https?:\/\/[^\s/]+\.[^\s]+$/.test(f.source_url)) return '來源網址要以 http 開頭。';
  return null;
}

// 作者修改後一律回到等待核可。
export async function saveStory(me: Account, id: string | null, f: StoryFields) {
  const v = [f.rule, f.title, f.body, f.source_name, f.source_url, nowIso()];
  if (id) {
    const r = await db().prepare("UPDATE member_stories SET rule = ?, title = ?, body = ?, source_name = ?, source_url = ?, updated_at = ?, status = 'pending', review_note = '', vectors = NULL WHERE id = ? AND author_id = ?").bind(...v, id, me.id).run();
    if (!r.meta.changes) return null;
  } else {
    id = newId();
    await db().prepare('INSERT INTO member_stories (rule, title, body, source_name, source_url, updated_at, id, author_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)').bind(...v, id, me.id).run();
  }
  await audit(me.id, 'story.submit', id);
  await notifyAdmins('story.pending', `有新的故事等待核可：${f.title}`, '/admin/stories/');
  return id;
}
export async function withdrawStory(me: Account, id: string) {
  const r = await db().prepare("UPDATE member_stories SET status = 'withdrawn', vectors = NULL, updated_at = ? WHERE id = ? AND author_id = ?").bind(nowIso(), id, me.id).run();
  if (r.meta.changes) await audit(me.id, 'story.withdraw', id);
  return r.meta.changes > 0;
}

// 核可時順便算好搜尋向量。updatedAt 要和管理員看到的一致，避免核可到剛改過的內容。
export async function reviewStory(admin: Account, id: string, approve: boolean, updatedAt: string, note: string): Promise<string | null> {
  const s = await storyById(id);
  if (admin.is_admin !== 1 || !s || s.updated_at !== updatedAt || s.status === 'withdrawn') return '這則故事剛改過或已撤回，請重新看過再決定。';
  if (!approve && !note) return '退回要寫原因，作者才知道怎麼改。';
  let vectors: string | null = null;
  if (approve) {
    try { vectors = JSON.stringify(await embed([`${s.title}。${s.body}`, principles.find((p) => p.rule === s.rule)!.line])); }
    catch (e) { console.error('story embed failed', e); return '搜尋服務暫時沒有回應，請稍後再按一次核可。'; }
  }
  const status = approve ? 'approved' : 'rejected';
  const r = await db().prepare('UPDATE member_stories SET status = ?, review_note = ?, vectors = ?, reviewed_by = ?, reviewed_at = ? WHERE id = ? AND updated_at = ?').bind(status, note, vectors, admin.id, nowIso(), id, updatedAt).run();
  if (!r.meta.changes) return '這則故事剛改過，請重新看過再決定。';
  await audit(admin.id, `story.${status}`, id, note ? { note } : undefined);
  const p = principles.find((x) => x.rule === s.rule)!;
  await notify(s.author_id, `story.${status}`, approve ? `你的故事「${s.title}」公開了。` : `你的故事「${s.title}」需要修改：${note}`, approve ? `/moves/${p.id}/` : `/account/stories/${id}/`);
  return null;
}
