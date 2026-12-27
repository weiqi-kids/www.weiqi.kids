// Lichess 每月公布的賽事轉播棋譜（真人比賽）：讀官方目錄、邊下載邊解壓、挑出高手對局、打包。不碰儲存，方便測試。
import { packChess, writePack } from './game-search.ts';
import { readPgn } from './records.ts';

export const LICHESS_URL = 'https://database.lichess.org/broadcast/', KEEP_MONTHS = 12, MIN_ELO = 2200, PER_PACK = 1000;
export const monthFile = (month: string) => `lichess_db_broadcast_${month.slice(0, 4)}-${month.slice(4)}.pgn.zip`;
// 一個月分成好幾包，編號是月份加兩位數（20261100、20261101…），跟著月份走，網址不會變。
export const packNo = (month: string, n: number) => Number(month) * 100 + n;
export function monthsIn(html: string): string[] {
  return [...new Set([...html.matchAll(/lichess_db_broadcast_(\d{4})-(\d{2})\.pgn\.zip/g)].map((m) => m[1] + m[2]))].sort().reverse();
}

// 一個月約 160 MB 的文字，不能整個放進記憶體，所以邊收邊解。zip 裡只有一個檔案。
export async function* unzip(body: AsyncIterable<Uint8Array>): AsyncGenerator<string> {
  let head = new Uint8Array(0), left = -1;
  const inflate = new DecompressionStream('deflate-raw'), writer = inflate.writable.getWriter();
  const feed = (async () => {
    for await (let chunk of body) {
      if (left < 0) {
        const all = new Uint8Array(head.length + chunk.length);
        all.set(head); all.set(chunk, head.length); head = all;
        const v = new DataView(head.buffer), start = head.length < 30 ? Infinity : 30 + v.getUint16(26, true) + v.getUint16(28, true);
        if (head.length < start) continue;
        left = v.getUint32(18, true);
        if (v.getUint32(0, true) !== 0x04034b50 || v.getUint16(8, true) !== 8 || !left || left === 0xffffffff) throw new Error('壓縮檔的格式變了');
        chunk = head.subarray(start);
      }
      if (left) { const part = chunk.subarray(0, left); left -= part.length; await writer.write(part as Uint8Array<ArrayBuffer>); }
    }
    if (left) throw new Error('下載不完整');
    await writer.close();
  })();
  feed.catch((e) => writer.abort(e).catch(() => {}));
  const reader = inflate.readable.getReader(), text = new TextDecoder();
  for (;;) { const { done, value } = await reader.read(); if (done) break; yield text.decode(value, { stream: true }); }
  await feed;
}

export async function* games(text: AsyncIterable<string>): AsyncGenerator<string> {
  let rest = '';
  for await (const part of text) {
    const list = (rest + part).split(/\n(?=\[Event ")/);
    rest = list.pop()!;
    yield* list;
  }
  if (rest.trim()) yield rest;
}

const tag = (pgn: string, k: string) => { const v = new RegExp(`^\\[${k} "((?:\\\\.|[^"])*)"\\]`, 'm').exec(pgn)?.[1].replace(/\\(.)/g, '$1').trim().slice(0, 80) ?? ''; return /^[?.]+$/.test(v) ? '' : v; };
export const fitting = (pgn: string) => tag(pgn, 'Variant') === 'Standard' && !tag(pgn, 'FEN') && Number(tag(pgn, 'WhiteElo')) >= MIN_ELO && Number(tag(pgn, 'BlackElo')) >= MIN_ELO;

// 每滿 1000 盤就交給 save 存起來。
export async function packMonth(list: AsyncIterable<string>, save: (pack: Uint8Array, n: number) => Promise<void>): Promise<{ games: number; skipped: number }> {
  let batch: Parameters<typeof writePack>[0] = [], total = 0, skipped = 0, n = 0;
  const seen = new Set<string>(), flush = async () => { await save(writePack(batch), n++); batch = []; };
  for await (const pgn of list) {
    const moves = fitting(pgn) ? readPgn(pgn.slice(pgn.indexOf('\n\n') + 2).replace(/\{[^}]*\}/g, ''))?.moves.map((m) => packChess(m as string)) ?? [] : [], id = moves.length ? `${tag(pgn, 'White')}|${tag(pgn, 'Black')}|${moves.join()}` : '';
    if (moves.length < 20 || seen.has(id)) { skipped++; continue; }
    seen.add(id); total++;
    const url = tag(pgn, 'GameURL').length < 80 ? tag(pgn, 'GameURL') : /^\[GameURL "(https:\/\/lichess\.org\/[^"\s]+)"\]/m.exec(pgn)?.[1] ?? '';
    batch.push({ meta: { b: tag(pgn, 'Black'), w: tag(pgn, 'White'), r: tag(pgn, 'Result'), e: tag(pgn, 'BroadcastName') || tag(pgn, 'Event'), d: (tag(pgn, 'UTCDate') || tag(pgn, 'Date')).replaceAll('.', '-'), u: url, s: '' }, moves });
    if (batch.length === PER_PACK) await flush();
  }
  if (batch.length) await flush();
  return { games: total, skipped };
}

// 官方每月放出上個月的檔，日期不固定（1 日到 16 日都有過）。上個月的拿到了，就等下個月再問。
export const lastMonth = (now: Date) => new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth() - 1, 1)).toISOString().slice(0, 7).replace('-', '');
