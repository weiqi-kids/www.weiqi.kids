// KataGo 每日評測對局：讀官方目錄、解開 tar、挑出適合給人看的對局、打包。不碰網路與儲存，方便測試。
import { packGo, writePack } from './game-search.ts';
import { readSgf } from './records.ts';
import type { Move } from './go.ts';

export const KEEP_DAYS = 365, RATING_URL = 'https://katagoarchive.org/kata1/ratinggames/';
export const fileName = (day: string) => `${day.slice(0, 4)}-${day.slice(4, 6)}-${day.slice(6)}rating.tar.bz2`;

// 目錄頁列出的日期，新的在前。官方約晚三、四天才上架，沒列出來的檔案會回 403，所以不猜日期。
export function daysIn(html: string): string[] {
  const days = [...html.matchAll(/(\d{4})-(\d{2})-(\d{2})rating\.tar\.bz2/g)].map((m) => m[1] + m[2] + m[3]);
  return [...new Set(days)].sort().reverse();
}
// 要補的日期：最近 keep 天裡還沒做好的，新的先做；試過 tries 次還失敗就不再自動重試。
export function missing(listed: string[], done: Map<string, { status: string; attempts: number }>, keep: number, tries: number): string[] {
  return listed.slice(0, keep).filter((d) => { const r = done.get(d); return !r || (r.status !== 'ready' && r.attempts < tries); });
}

export function* untar(tar: Uint8Array): Generator<{ name: string; text: string }> {
  const utf8 = new TextDecoder(), field = (at: number, n: number) => utf8.decode(tar.subarray(at, at + n)).replace(/\0.*$/s, '').trim();
  for (let at = 0; at + 512 <= tar.length && tar[at];) {
    const size = Number.parseInt(field(at + 124, 12) || '0', 8), type = tar[at + 156], from = at + 512;
    if (!Number.isFinite(size) || from + size > tar.length) throw new Error('壓縮檔不完整');
    if (type === 48 || type === 0) yield { name: field(at, 100), text: utf8.decode(tar.subarray(from, from + size)) };
    at = from + Math.ceil(size / 512) * 512;
  }
}

const tag = (head: string, k: string) => new RegExp(`(?:^|[^A-Z])${k}\\[([^\\]]*)\\]`).exec(head)?.[1] ?? '';
// 「kata1-b18c384nbt-s7436087296-d3643132126」只留得出是哪一種網路的部分。
const player = (s: string) => { const m = /^kata1-(.+?)-s\d+M?-d\d+M?$/.exec(s); return m ? `KataGo ${m[1]}` : s.slice(0, 80); };
const MIN_MOVES = 30;
// 十九路、空盤開始、不讓子、一般貼目。評測裡有少數故意設成怪貼目的對局，對看棋的人沒有意義。
export function fitting(sgf: string): boolean {
  const head = sgf.split(/;\s*[BW]\[/, 1)[0], komi = Number(tag(head, 'KM'));
  return tag(head, 'SZ') === '19' && !/A[BW]\[/.test(head) && Number(tag(head, 'HA') || 0) === 0 && komi >= 5.5 && komi <= 7.5 && !/gtype=(?!normal\b)|initTurnNum=(?!0\b)/.test(head);
}

export function packDay(tar: Uint8Array, day: string): { pack: Uint8Array; games: number; skipped: number } {
  const games: Parameters<typeof writePack>[0] = [], seen = new Set<string>(), d = `${day.slice(0, 4)}-${day.slice(4, 6)}-${day.slice(6)}`;
  let skipped = 0;
  for (const { name, text } of untar(tar)) {
    if (!name.endsWith('.sgf')) continue;
    const r = fitting(text) ? readSgf(text) : null, moves = r?.moves.map((m) => packGo(m as Move)) ?? [], id = moves.join();
    if (moves.length < MIN_MOVES || seen.has(id)) { skipped++; continue; }
    seen.add(id);
    games.push({ meta: { b: player(tag(text, 'PB')), w: player(tag(text, 'PW')), r: tag(text, 'RE').slice(0, 20), e: `KataGo 評測對局（${/scoreTERRITORY/.test(tag(text, 'RU')) ? '數目' : '數子'}，貼 ${Number(tag(text, 'KM'))}）`, d, u: '', s: '' }, moves });
  }
  return { pack: writePack(games), games: games.length, skipped };
}

// 官方每天台北時間約 21:00 上架一個檔，所以每天 22:00（UTC 14:00）去拿一次。
// 只有這幾種情況才在下個整點再試：上次沒檢查成、讀不到官方目錄、有日子沒成功、還沒補滿。
export const CHECK_HOUR = 14;
export function due(now: number, last: { checked_at: string | null; check_error: string }, days: { status: string; attempts: number }[], keep: number, tries: number): boolean {
  const today = new Date(now).setUTCHours(CHECK_HOUR, 0, 0, 0), slot = today > now ? today - 86_400_000 : today;
  return !last.checked_at || Date.parse(last.checked_at) < slot || !!last.check_error || days.length < keep || days.some((d) => d.status === 'failed' && d.attempts < tries);
}
