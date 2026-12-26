// 找對局的棋譜自動更新（流程見 docs/agents/game-feed.md）。每小時的排程呼叫 updateFeed()：
// 讀官方目錄 → 找出還沒做的日期 → 下載、篩選、打包放進 R2 → 記在資料庫 → 刪掉過期的日子。
// 重跑不會重複：一天一個檔案，同一天再做一次就是覆蓋。
import { env } from 'cloudflare:workers';
import unbzip from 'seek-bzip';
import { daysIn, fileName, missing, packDay } from '../lib/kata-feed';
import { nowIso } from './crypto';
import { db } from './db';
import { notifyAdmins } from './notify';

export const FEED = {
  id: 'kata1', name: 'KataGo 評測對局（AI 對 AI，每日更新）', url: 'https://katagoarchive.org/kata1/',
  license: '官方提供免費下載', licenseUrl: 'https://katagoarchive.org/kata1/DISCLAIMER.txt',
};
export const KEEP_DAYS = 30, TRIES = 5;
const BASE = 'https://katagoarchive.org/kata1/ratinggames/', PER_RUN = 1, CHECK_EVERY = 6 * 3_600_000, MAX_BYTES = 12_000_000;

export interface FeedDay { day: string; status: 'ready' | 'failed'; games: number; skipped: number; attempts: number; error: string; updated_at: string }
export interface Feed { enabled: number; public: number; checked_at: string | null; check_error: string }
export const feedState = () => db().prepare('SELECT enabled, public, checked_at, check_error FROM game_feeds WHERE id = ?').bind(FEED.id).first<Feed>();
export const feedDays = async () => (await db().prepare('SELECT * FROM game_feed_days WHERE feed = ? ORDER BY day DESC').bind(FEED.id).all<FeedDay>()).results;
export const dayKey = (day: string | number) => `games/${FEED.id}/${day}.bin`;

// 429 是官方嫌請求太密：這次就停手，下個小時再來，不算失敗。
class Busy extends Error {}
const get = async (path: string) => {
  const r = await fetch(BASE + path, { headers: { 'User-Agent': 'game-record-sync/1.0' }, signal: AbortSignal.timeout(60_000) });
  if (r.status === 429) throw new Busy('官方網站請我們慢一點（429），下個小時再試');
  if (!r.ok) throw new Error(`官方網站回應 ${r.status}`);
  return r;
};

async function addDay(day: string): Promise<void> {
  const r = await get(fileName(day));
  if (Number(r.headers.get('content-length')) > MAX_BYTES) throw new Error('檔案比平常大很多，沒有處理');
  const file = Buffer.from(await r.arrayBuffer()), size = Number(r.headers.get('content-length'));
  if (size && size !== file.length) throw new Error('下載的大小不對');
  const { pack, games, skipped } = packDay(unbzip.decode(file), day);
  if (!games) throw new Error('檔案裡沒有合用的對局');
  await env.UPLOADS!.put(dayKey(day), pack, { httpMetadata: { contentType: 'application/octet-stream' } });
  await db().prepare(`INSERT INTO game_feed_days (feed, day, status, games, skipped, attempts, error, updated_at) VALUES (?1, ?2, 'ready', ?3, ?4, 1, '', ?5)
    ON CONFLICT (feed, day) DO UPDATE SET status = 'ready', games = ?3, skipped = ?4, attempts = attempts + 1, error = '', updated_at = ?5`).bind(FEED.id, day, games, skipped, nowIso()).run();
}

// force：管理員按「現在更新」，不等六小時，也重試已經放棄的日子。
export async function updateFeed(force = false): Promise<{ added: string[]; left: number; error: string }> {
  const added: string[] = [], state = await feedState();
  let error = '';
  if (!state || (!state.enabled && !force)) return { added, left: 0, error };
  const days = await feedDays(), known = new Map(days.map((d) => [d.day, d]));
  const busy = days.filter((d) => d.status === 'ready').length < KEEP_DAYS || days.some((d) => d.status === 'failed' && d.attempts < TRIES);
  if (!force && !busy && state.checked_at && Date.now() - Date.parse(state.checked_at) < CHECK_EVERY) return { added, left: 0, error };

  let listed: string[] = [];
  try {
    listed = daysIn(await (await get('index.html')).text());
    if (!listed.length) throw new Error('官方目錄的格式變了，讀不到日期');
  } catch (e) {
    error = (e as Error).message;
    if (e instanceof Busy) return { added, left: 0, error };
  }
  // 只在剛開始壞掉時通知一次，避免每小時吵人。
  if (error && !state.check_error) await notifyAdmins('game-feed', `棋譜自動更新讀不到官方目錄：${error}`, '/admin/games/');
  await db().prepare('UPDATE game_feeds SET checked_at = ?, check_error = ? WHERE id = ?').bind(nowIso(), error, FEED.id).run();
  if (error) return { added, left: 0, error };

  const todo = missing(listed, known, KEEP_DAYS, force ? Infinity : TRIES);
  for (const day of todo.slice(0, PER_RUN)) {
    try { await addDay(day); added.push(day); } catch (e) {
      error = (e as Error).message.slice(0, 200);
      if (e instanceof Busy) break;
      const n = (known.get(day)?.attempts ?? 0) + 1;
      await db().prepare(`INSERT INTO game_feed_days (feed, day, status, attempts, error, updated_at) VALUES (?1, ?2, 'failed', 1, ?3, ?4)
        ON CONFLICT (feed, day) DO UPDATE SET status = 'failed', attempts = attempts + 1, error = ?3, updated_at = ?4`).bind(FEED.id, day, error, nowIso()).run();
      if (n === TRIES) await notifyAdmins('game-feed', `${day} 的棋譜試了 ${TRIES} 次都沒有成功：${error}`, '/admin/games/');
    }
  }
  // 過期的日子：先刪紀錄（搜尋就不會再用到），再刪檔案。
  const oldest = listed.slice(0, KEEP_DAYS).at(-1)!;
  for (const { day } of days.filter((d) => d.day < oldest)) {
    await db().prepare('DELETE FROM game_feed_days WHERE feed = ? AND day = ?').bind(FEED.id, day).run();
    await env.UPLOADS!.delete(dayKey(day));
  }
  return { added, left: todo.length - added.length, error };
}
