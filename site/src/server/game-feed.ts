// 找對局的棋譜自動更新（流程見 docs/agents/game-feed.md）。每小時的排程呼叫 updateFeeds()：
// 讀官方目錄 → 找出還沒做的日期或月份 → 下載、篩選、打包放進 R2 → 記在資料庫 → 刪掉過期的日子。
// 重跑不會重複：圍棋一天一包、西洋棋一個月幾包，同一份再做一次就是覆蓋。
import { env } from 'cloudflare:workers';
import unbzip from 'seek-bzip';
import type { Kind } from '../lib/game-search';
import { KEEP_MONTHS, PER_PACK, packNo } from '../lib/lichess-feed';
import { KEEP_DAYS, RATING_URL, daysIn, fileName, missing, packDay } from '../lib/kata-feed';
import { nowIso } from './crypto';
import { db } from './db';
import { notifyAdmins } from './notify';

interface FeedDef {
  id: string; game: Kind; name: string; url: string; license: string; licenseUrl: string;
  unit: '天' | '月'; keep: number;
  packs: (d: { day: string; games: number }) => { n: number; size: number }[];
  self: boolean; // true：網站自己抓。false：計算量超過 Cloudflare 免費方案，由主機每天執行 scripts/fill-games.mjs
}
export const FEEDS: FeedDef[] = [
  {
    id: 'kata1', game: 'go', name: 'KataGo 評測對局（AI 對 AI，每日更新）', url: 'https://katagoarchive.org/kata1/',
    license: '官方提供免費下載', licenseUrl: 'https://katagoarchive.org/kata1/DISCLAIMER.txt',
    unit: '天', keep: KEEP_DAYS, self: true,
    packs: (d) => [{ n: Number(d.day), size: d.games }],
  },
  {
    id: 'lichess', game: 'chess', name: 'Lichess 賽事轉播（真人比賽，每月更新）', url: 'https://database.lichess.org/#broadcasts',
    license: 'CC BY-SA 4.0', licenseUrl: 'https://creativecommons.org/licenses/by-sa/4.0/',
    unit: '月', keep: KEEP_MONTHS, self: false,
    packs: (d) => Array.from({ length: Math.ceil(d.games / PER_PACK) }, (_, i) => ({ n: packNo(d.day, i), size: Math.min(PER_PACK, d.games - i * PER_PACK) })),
  },
];
export const TRIES = 5;
const PER_RUN = 1, MAX_BYTES = 12_000_000, CHECK_EVERY = 6 * 3_600_000;

export interface FeedDay { day: string; status: 'ready' | 'failed'; games: number; skipped: number; attempts: number; error: string; updated_at: string }
export interface Feed { enabled: number; public: number; checked_at: string | null; check_error: string }
export const feedState = (id: string) => db().prepare('SELECT enabled, public, checked_at, check_error FROM game_feeds WHERE id = ?').bind(id).first<Feed>();
export const feedDays = async (id: string) => (await db().prepare('SELECT * FROM game_feed_days WHERE feed = ? ORDER BY day DESC').bind(id).all<FeedDay>()).results;
export const packKey = (feed: string, n: number) => `games/${feed}/${n}.bin`;

// 429 是官方嫌請求太密：這次就停手，下個小時再來，不算失敗。
class Busy extends Error {}
const get = async (url: string) => {
  const r = await fetch(url, { headers: { 'User-Agent': 'game-record-sync/1.0' }, signal: AbortSignal.timeout(60_000) });
  if (r.status === 429) throw new Busy('官方網站請我們慢一點（429），下個小時再試');
  if (!r.ok) throw new Error(`官方網站回應 ${r.status}`);
  return r;
};
const record = (feed: string, day: string, status: 'ready' | 'failed', error: string, games = 0, skipped = 0, tried = 0) =>
  db().prepare(`INSERT INTO game_feed_days (feed, day, status, games, skipped, attempts, error, updated_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
    ON CONFLICT (feed, day) DO UPDATE SET status = ?3, games = ?4, skipped = ?5, attempts = attempts + ?6, error = ?7, updated_at = ?8`).bind(feed, day, status, games, skipped, tried, error, nowIso()).run();

async function addDay(f: FeedDef, day: string): Promise<void> {
  const r = await get(RATING_URL + fileName(day));
  if (Number(r.headers.get('content-length')) > MAX_BYTES) throw new Error('檔案比平常大很多，沒有處理');
  await record(f.id, day, 'failed', '處理到一半中斷', 0, 0, 1); // 先記一次，萬一半路被中斷也算數，不會無限重試
  const file = Buffer.from(await r.arrayBuffer()), size = Number(r.headers.get('content-length'));
  if (size && size !== file.length) throw new Error('下載的大小不對');
  const { pack, games, skipped } = packDay(unbzip.decode(file), day);
  if (!games) throw new Error('檔案裡沒有合用的對局');
  await env.UPLOADS!.put(packKey(f.id, Number(day)), pack, { httpMetadata: { contentType: 'application/octet-stream' } });
  await record(f.id, day, 'ready', '', games, skipped);
}

export async function updateFeeds() {
  for (const f of FEEDS.filter((f) => f.self)) try { await updateFeed(f); } catch (e) { console.error('game feed failed', f.id, e); }
}
// force：管理員按「現在更新」，不等六小時，也重試已經放棄的日子。
export async function updateFeed(f: FeedDef, force = false): Promise<{ added: string[]; left: number; error: string }> {
  const added: string[] = [], state = await feedState(f.id);
  let error = '';
  if (!state || (!state.enabled && !force)) return { added, left: 0, error };
  const days = await feedDays(f.id), known = new Map(days.map((d) => [d.day, d]));
  const busy = days.filter((d) => d.status === 'ready').length < f.keep || days.some((d) => d.status === 'failed' && d.attempts < TRIES);
  if (!force && !busy && state.checked_at && Date.now() - Date.parse(state.checked_at) < CHECK_EVERY) return { added, left: 0, error };

  let listed: string[] = [];
  try {
    listed = daysIn(await (await get(`${RATING_URL}index.html`)).text());
    if (!listed.length) throw new Error('官方目錄的格式變了，讀不到日期');
  } catch (e) {
    error = (e as Error).message;
    if (e instanceof Busy) return { added, left: 0, error };
  }
  // 只在剛開始壞掉時通知一次，避免每小時吵人。
  if (error && !state.check_error) await notifyAdmins('game-feed', `${f.name}讀不到官方目錄：${error}`, '/admin/games/');
  await db().prepare('UPDATE game_feeds SET checked_at = ?, check_error = ? WHERE id = ?').bind(nowIso(), error, f.id).run();
  if (error) return { added, left: 0, error };

  const todo = missing(listed, known, f.keep, force ? Infinity : TRIES);
  for (const day of todo.slice(0, PER_RUN)) {
    try { await addDay(f, day); added.push(day); } catch (e) {
      error = (e as Error).message.slice(0, 200);
      if (e instanceof Busy) break;
      const now = (await feedDays(f.id)).find((d) => d.day === day), before = known.get(day)?.attempts ?? 0, n = before + 1;
      await record(f.id, day, 'failed', error, 0, 0, (now?.attempts ?? 0) > before ? 0 : 1);
      if (n === TRIES) await notifyAdmins('game-feed', `${day} 的棋譜試了 ${TRIES} 次都沒有成功：${error}`, '/admin/games/');
    }
  }
  // 過期的日子：先刪紀錄（搜尋就不會再用到），再刪檔案。
  const oldest = listed.slice(0, f.keep).at(-1)!;
  for (const d of days.filter((d) => d.day < oldest)) {
    await db().prepare('DELETE FROM game_feed_days WHERE feed = ? AND day = ?').bind(f.id, d.day).run();
    if (d.games) await env.UPLOADS!.delete(f.packs(d).map((p) => packKey(f.id, p.n)));
  }
  return { added, left: todo.length - added.length, error };
}
