#!/usr/bin/env node
// 一次補滿近一年的棋譜：圍棋 KataGo 評測對局、西洋棋 Lichess 賽事轉播（平常自動更新，見 docs/agents/game-feed.md）。
//   pnpm games:fill --remote                 # 圍棋
//   pnpm games:fill --remote --feed lichess  # 西洋棋
//   pnpm games:fill --production             # 改到正式站（不加就是測試站）
// 已經有的日子會跳過，中途停掉再跑一次就會接著補。圍棋每個檔間隔 40 秒，遇到 429 停 10 分鐘。
import { execFile } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseArgs, promisify } from 'node:util';
import unbzip from 'seek-bzip';
import { KEEP_MONTHS, LICHESS_URL, PER_PACK, games as pgns, monthFile, monthsIn, lastMonth, packMonth, packNo, unzip } from '../src/lib/lichess-feed.ts';
import { KEEP_DAYS, RATING_URL, daysIn, fileName, packDay } from '../src/lib/kata-feed.ts';

const { values: o } = parseArgs({ options: { remote: { type: 'boolean' }, production: { type: 'boolean' }, local: { type: 'boolean' }, db: { type: 'string', default: 'weiqi-kids-staging-camp' }, bucket: { type: 'string', default: 'weiqi-kids-staging-uploads' }, feed: { type: 'string', default: 'kata1' } } });
if (o.production) Object.assign(o, { remote: true, db: 'weiqi-kids-camp', bucket: 'weiqi-kids-uploads' });
if (Boolean(o.remote) === Boolean(o.local)) { console.error('請指定 --remote（線上）或 --local（本機）。'); process.exit(1); }
const dir = mkdtempSync(join(tmpdir(), 'fill-')), file = join(dir, 'day.bin'), where = o.remote ? '--remote' : '--local';
process.on('exit', () => rmSync(dir, { recursive: true, force: true }));
const run = promisify(execFile), wrangler = async (...a) => (await run('npx', ['wrangler', ...a, where, '-c', 'wrangler.jsonc', `--env=${o.production ? 'production' : ''}`], { maxBuffer: 1 << 26 })).stdout;
const sql = async (q) => JSON.parse(await wrangler('d1', 'execute', o.db, '--json', '--command', q))[0].results;
const sleep = (s) => new Promise((done) => setTimeout(done, s * 1000));
const get = (url) => fetch(url, { headers: { 'User-Agent': 'game-record-sync/1.0' }, signal: AbortSignal.timeout(900_000) });

const FEEDS = {
  kata1: { base: RATING_URL, index: 'index.html', list: daysIn, keep: KEEP_DAYS, file: fileName, gap: 40, async pack(r, day, save) {
    const data = Buffer.from(await r.arrayBuffer()), size = Number(r.headers.get('content-length'));
    if (size && size !== data.length) throw new Error('下載的大小不對');
    const p = packDay(unbzip.decode(data), day);
    if (p.games) await save(p.pack, day);
    return p;
  } },
  lichess: { base: LICHESS_URL, index: '', list: monthsIn, keep: KEEP_MONTHS, file: monthFile, gap: 5, pack: (r, month, save) => packMonth(pgns(unzip(r.body)), (p, n) => save(p, packNo(month, n))) },
};
const feed = FEEDS[o.feed];
if (!feed) { console.error(`--feed 要是 ${Object.keys(FEEDS).join(' 或 ')}`); process.exit(1); }
const state = (await sql(`SELECT enabled FROM game_feeds WHERE id = '${o.feed}'`))[0];
if (!state?.enabled) { console.log('已在管理頁暫停，這次不做。'); process.exit(); }
const checked = (error) => sql(`UPDATE game_feeds SET checked_at = '${new Date().toISOString()}', check_error = '${error}' WHERE id = '${o.feed}'`);
const have = new Set((await sql(`SELECT day FROM game_feed_days WHERE feed = '${o.feed}' AND status = 'ready'`)).map((r) => r.day));
if (o.feed === 'lichess' && have.has(lastMonth(new Date())) && have.size >= feed.keep) { console.log('上個月的已經有了，等下個月。'); process.exit(); }
const index = await get(feed.base + feed.index);
if (!index.ok) { await checked(`官方網站回應 ${index.status}`); console.error(`讀不到官方目錄：${index.status}`); process.exit(1); }
const listed = feed.list(await index.text()).slice(0, feed.keep);
await checked(listed.length ? '' : '官方目錄的格式變了，讀不到日期');
if (!listed.length) { console.error('官方目錄的格式變了，讀不到日期'); process.exit(1); }
const todo = listed.filter((d) => !have.has(d)), failed = [];
console.log(`已有 ${have.size} 份，要補 ${todo.length} 份`);
for (const day of todo) {
  await sleep(feed.gap);
  try {
    let r = await get(feed.base + feed.file(day));
    for (let i = 0; r.status === 429 && i < 6; i++) { console.log(`${day} 429，停 10 分鐘`); await sleep(600); r = await get(feed.base + feed.file(day)); }
    if (r.status === 429) { console.error('官方一直請我們慢一點，先停下來，晚點再跑。'); process.exit(1); }
    if (!r.ok) throw new Error(`官方網站回應 ${r.status}`);
    const { games, skipped } = await feed.pack(r, day, async (pack, n) => {
      writeFileSync(file, pack);
      await wrangler('r2', 'object', 'put', `${o.bucket}/games/${o.feed}/${n}.bin`, '--file', file, '--content-type', 'application/octet-stream');
    });
    if (!games) throw new Error('沒有合用的對局');
    await sql(`INSERT OR REPLACE INTO game_feed_days (feed, day, status, games, skipped, attempts, error, updated_at) VALUES ('${o.feed}', '${day}', 'ready', ${games}, ${skipped}, 1, '', '${new Date().toISOString()}')`);
    console.log(day, games, skipped);
  } catch (e) {
    await sql(`INSERT INTO game_feed_days (feed, day, status, attempts, error, updated_at) VALUES ('${o.feed}', '${day}', 'failed', 1, '${e.message.replace(/'/g, '').slice(0, 150)}', '${new Date().toISOString()}') ON CONFLICT (feed, day) DO UPDATE SET attempts = attempts + 1, error = excluded.error, updated_at = excluded.updated_at`).catch(() => {});
    failed.push(day); console.log(day, '沒有成功：', e.message.slice(0, 200)); }
}
// 西洋棋過期的月份在這裡清（圍棋由網站清）。
if (o.feed === 'lichess') for (const { day, games } of await sql(`SELECT day, games FROM game_feed_days WHERE feed = 'lichess' AND day < '${listed.at(-1)}'`)) {
  await sql(`DELETE FROM game_feed_days WHERE feed = 'lichess' AND day = '${day}'`);
  for (let i = 0; i < Math.ceil(games / PER_PACK); i++) await wrangler('r2', 'object', 'delete', `${o.bucket}/games/lichess/${packNo(day, i)}.bin`);
}
console.log(`完成，沒有成功的 ${failed.length} 份`, failed.join(' '));
