// 直播間的資料庫部分；即時同步在 live-room.ts（Durable Object）。
import { env } from 'cloudflare:workers';
import { db, audit } from './db';
import { newId, nowIso } from './crypto';
import type { GameId } from '../lib/board-games';
import type { Account } from './types';

export interface LiveRoomRow {
  id: string; host_id: string; host: string; title: string; game: GameId; video_id: string; voice: number;
  status: 'live' | 'ended' | 'removed'; moves: string; start: string; created_at: string; ended_at: string | null;
}
const SELECT = 'SELECT r.*, a.display_name AS host FROM live_rooms r JOIN accounts a ON a.id = r.host_id';
export const liveRooms = async (status: 'live' | 'ended', limit = 30) => (await db().prepare(`${SELECT} WHERE r.status = ? ORDER BY r.created_at DESC LIMIT ?`).bind(status, limit).all<LiveRoomRow>()).results;
export const liveRoom = (id: string) => db().prepare(`${SELECT} WHERE r.id = ? AND r.status != 'removed'`).bind(id).first<LiveRoomRow>();

// 發言資格：成年聲明與全站禁言。
export const speaker = (id: string) => db().prepare('SELECT adult_declared_at, muted_at FROM accounts WHERE id = ?').bind(id).first<{ adult_declared_at: string | null; muted_at: string | null }>();
export async function declareAdult(me: Account) {
  await db().prepare('UPDATE accounts SET adult_declared_at = COALESCE(adult_declared_at, ?) WHERE id = ?').bind(nowIso(), me.id).run();
  await audit(me.id, 'account.adult', me.id);
}

export function youtubeId(url: string): string | null {
  try {
    const u = new URL(url), host = u.hostname.replace(/^(www|m)\./, '');
    const id = host === 'youtu.be' ? u.pathname.slice(1) : host === 'youtube.com' ? u.searchParams.get('v') ?? /^\/(?:live|embed|shorts)\/([^/]+)/.exec(u.pathname)?.[1] : null;
    return id && /^[\w-]{11}$/.test(id) ? id : null;
  } catch { return null; }
}

// 一個人同時只能開一間，避免洗版；開新的之前，頁面會先問要不要結束這一間。
export const myLiveRoom = (me: Account) => db().prepare("SELECT id, title, game FROM live_rooms WHERE host_id = ? AND status = 'live' ORDER BY created_at DESC").bind(me.id).first<{ id: string; title: string; game: GameId }>();
export const endRoom = (id: string, by: Account) => env.LIVE.get(env.LIVE.idFromName(id)).finish('ended', by.id, id);
export async function openRoom(me: Account, f: { title: string; game: GameId; video_id: string; voice: boolean }) {
  const id = newId();
  await db().prepare('INSERT INTO live_rooms (id, host_id, title, game, video_id, voice) VALUES (?, ?, ?, ?, ?, ?)').bind(id, me.id, f.title, f.game, f.video_id, f.voice ? 1 : 0).run();
  await audit(me.id, 'live.open', id);
  return id;
}
