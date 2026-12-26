// 棋譜資料庫：由 scripts/import-games.mjs 打包放進 R2，或由 game-feed.ts 每天自動更新，這裡只讀。目錄檔最後才換，匯入途中不會讀到一半。
import { env } from 'cloudflare:workers';
import { FEEDS, feedDays, feedState, packKey } from './game-feed';
import { chessMatcher, goMatcher, readGoQuery, readPack, scan, shapeOf, stonesIn, type Area, type Kind, type Match, type Meta, type Pack } from '../lib/game-search';

export interface Collection { id: string; game: Kind; name: string; license: string; licenseUrl: string; url: string; count: number; packs: number; version: string; parts?: { n: number; size: number }[]; hidden?: boolean } // parts：自動更新的棋譜，每一包的編號與盤數
export const MANIFEST = 'games/index.json';
const PACKS_PER_CALL = 8; // 一次請求掃幾包（一包約 1000 盤）。免費方案的計算時間很短，掃太多會被中斷（1102）
export const PAGE = 24;

let list: { at: number; items: Collection[] } | null = null;
// admin：連還沒公開的棋譜一起列出來，讓管理員先看。
export async function collections(admin = false): Promise<Collection[]> {
  if (!list || Date.now() - list.at >= 60_000) {
    const [obj, ...feeds] = await Promise.all([env.UPLOADS?.get(MANIFEST), ...FEEDS.map(async (f) => {
      const [state, days] = await Promise.all([feedState(f.id), feedDays(f.id)]), parts = days.filter((d) => d.status === 'ready').flatMap(f.packs);
      const { id, game, name, license, licenseUrl, url } = f;
      return { id, game, name, license, licenseUrl, url, count: parts.reduce((n, p) => n + p.size, 0), packs: parts.length, version: '', parts, hidden: !state?.public };
    })]);
    list = { at: Date.now(), items: [...feeds.filter((c) => c.packs), ...(obj ? ((await obj.json()) as Collection[]) : [])] };
  }
  return admin ? list.items : list.items.filter((c) => !c.hidden);
}
export const refreshCollections = () => { list = null; };

// 一批棋譜分成哪幾包。自動更新的用日期當編號，新的進來，舊的網址不會變。
const packsOf = (c: Collection) => c.parts?.map((p) => ({ c, ...p })) ?? Array.from({ length: c.packs }, (_, n) => ({ c, n, size: Math.min(1000, c.count - n * 1000) }));

// 只存下載完的資料：Workers 不允許一個請求等另一個請求還沒完成的下載。
const cache = new Map<string, Pack>();
async function pack(c: Collection, n: number): Promise<Pack | null> {
  const key = c.parts ? packKey(c.id, n) : `games/${c.id}/${c.version}/${n}.bin`, hit = cache.get(key);
  if (hit) return hit;
  const obj = await env.UPLOADS!.get(key);
  if (!obj) return null;
  const data = readPack(await obj.arrayBuffer());
  cache.set(key, data);
  if (cache.size > 24) cache.delete(cache.keys().next().value!);
  return data;
}

export interface FoundGame extends Omit<Meta, 'u' | 'n'> { id: string; total: number; at: number; area: Area | null; moves: number[]; source: string }
export interface Found { hits: FoundGame[]; next: string; done: number; total: number; packs: number; step: number }

export async function findGames(q: URLSearchParams, admin = false): Promise<Found | { error: string }> {
  const game: Kind = q.get('game') === 'chess' ? 'chess' : 'go', text = (q.get('q') ?? '').trim().slice(0, 60);
  let match: Match | null = null;
  if (game === 'go') {
    const read = readGoQuery(q);
    if (!read) return { error: '棋形讀不出來，請重新擺一次。' };
    const shape = shapeOf(read.stones, read.range), n = stonesIn(shape);
    if (n >= 2) match = goMatcher(shape) as Match;
    else if (n || !text) return { error: '範圍裡至少要有 2 顆棋子。' };
  } else if (q.get('fen')) {
    match = chessMatcher(q.get('fen')!.slice(0, 100)) as Match | null;
    if (!match) return { error: '局面讀不出來，請重新擺一次。' };
  }
  if (!match && !text) return { error: '先在棋盤上走幾步，或寫棋手、賽事的名字。' };

  const all = (await collections(admin)).filter((c) => c.game === game), total = all.reduce((n, c) => n + c.count, 0);
  const packs = all.flatMap(packsOf);
  const [, p, s] = /^(\d{1,6})\.(\d{1,6})$/.exec(q.get('from') ?? '') ?? [0, '0', '0'];
  let at = Number(p), skip = Number(s);
  const step = game === 'chess' && !match ? PACKS_PER_CALL / 2 : PACKS_PER_CALL; // 西洋棋只找名字時，每盤的目錄較長，一次少掃一點
  const end = Math.min(packs.length, at + step), hits: FoundGame[] = [];
  const loading = packs.slice(at, end).map(({ c, n }) => pack(c, n)), first = at;
  for (; at < end && hits.length < PAGE; at++, skip = 0) {
    const data = await loading[at - first], { c, n } = packs[at];
    if (!data) return { error: '棋譜資料庫正在更新，請稍後再試。' };
    const r = scan(data, match, text, skip, PAGE - hits.length), offsets = starts(data);
    for (const h of r.hits) {
      const { u: _u, n: total, ...m } = data.meta[h.index];
      hits.push({ ...m, id: `${c.id}.${n}.${h.index}`, total, at: h.at, area: h.area, moves: [...data.moves.subarray(offsets[h.index], offsets[h.index] + h.at)], source: c.name });
    }
    if (r.next >= 0) { skip = r.next; break; }
  }
  const before = packs.slice(0, at).reduce((sum, x) => sum + x.size, 0);
  return { hits, next: at < packs.length ? `${at}.${skip}` : '', done: before + (at < packs.length ? skip : 0), total, packs: packs.length, step };
}
const starts = (p: Pack) => { const out = [0]; for (const m of p.meta) out.push(out[out.length - 1] + m.n); return out; };

export async function readGame(id: string, admin = false) {
  const m = /^([a-z0-9-]{1,40})\.(\d{1,8})\.(\d{1,4})$/.exec(id);
  const c = m && (await collections(admin)).find((x) => x.id === m[1]);
  if (!m || !c || !packsOf(c).some((p) => p.n === Number(m[2]))) return null;
  const data = await pack(c, Number(m[2])), index = Number(m[3]);
  if (!data?.meta[index]) return null;
  const from = starts(data)[index];
  return { meta: data.meta[index], moves: [...data.moves.subarray(from, from + data.meta[index].n)], collection: c };
}
