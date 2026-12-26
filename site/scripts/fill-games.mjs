#!/usr/bin/env node
// 一次補滿近 365 天的 KataGo 評測對局（平常由網站排程每天更新，見 docs/agents/game-feed.md）。
//   pnpm games:fill --remote
// 已經有的日子會跳過，中途停掉再跑一次就會接著補。每個檔間隔 40 秒，遇到 429 停 10 分鐘。
import { execFile } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseArgs, promisify } from 'node:util';
import unbzip from 'seek-bzip';
import { KEEP_DAYS, RATING_URL, daysIn, fileName, packDay } from '../src/lib/kata-feed.ts';

const { values: o } = parseArgs({ options: { remote: { type: 'boolean' }, local: { type: 'boolean' }, db: { type: 'string', default: 'weiqi-kids-staging-camp' }, bucket: { type: 'string', default: 'weiqi-kids-staging-uploads' }, gap: { type: 'string', default: '40' } } });
if (Boolean(o.remote) === Boolean(o.local)) { console.error('請指定 --remote（線上）或 --local（本機）。'); process.exit(1); }
const dir = mkdtempSync(join(tmpdir(), 'fill-')), file = join(dir, 'day.bin'), where = o.remote ? '--remote' : '--local';
process.on('exit', () => rmSync(dir, { recursive: true, force: true }));
const run = promisify(execFile), wrangler = async (...a) => (await run('npx', ['wrangler', ...a, where, '-c', 'wrangler.jsonc'], { maxBuffer: 1 << 26 })).stdout;
const sql = async (q) => JSON.parse(await wrangler('d1', 'execute', o.db, '--json', '--command', q))[0].results;
const sleep = (s) => new Promise((done) => setTimeout(done, s * 1000));
const get = (path) => fetch(RATING_URL + path, { headers: { 'User-Agent': 'game-record-sync/1.0' }, signal: AbortSignal.timeout(120_000) });

const index = await get('index.html');
if (!index.ok) { console.error(`讀不到官方目錄：${index.status}`); process.exit(1); }
const have = new Set((await sql("SELECT day FROM game_feed_days WHERE feed = 'kata1' AND status = 'ready'")).map((r) => r.day));
const todo = daysIn(await index.text()).slice(0, KEEP_DAYS).filter((d) => !have.has(d)), failed = [];
console.log(`已有 ${have.size} 天，要補 ${todo.length} 天`);
for (const day of todo) {
  await sleep(Number(o.gap));
  try {
    let r = await get(fileName(day));
    for (let i = 0; r.status === 429 && i < 6; i++) { console.log(`${day} 429，停 10 分鐘`); await sleep(600); r = await get(fileName(day)); }
    if (r.status === 429) { console.error('官方一直請我們慢一點，先停下來，晚點再跑。'); process.exit(1); }
    if (!r.ok) throw new Error(`官方網站回應 ${r.status}`);
    const data = Buffer.from(await r.arrayBuffer()), size = Number(r.headers.get('content-length'));
    if (size && size !== data.length) throw new Error('下載的大小不對');
    const { pack, games, skipped } = packDay(unbzip.decode(data), day);
    if (!games) throw new Error('沒有合用的對局');
    writeFileSync(file, pack);
    await wrangler('r2', 'object', 'put', `${o.bucket}/games/kata1/${day}.bin`, '--file', file, '--content-type', 'application/octet-stream');
    await sql(`INSERT OR REPLACE INTO game_feed_days (feed, day, status, games, skipped, attempts, error, updated_at) VALUES ('kata1', '${day}', 'ready', ${games}, ${skipped}, 1, '', '${new Date().toISOString()}')`);
    console.log(day, games, skipped);
  } catch (e) { failed.push(day); console.log(day, '沒有成功：', e.message.slice(0, 200)); }
}
console.log(`完成，沒有成功的 ${failed.length} 天`, failed.join(' '));
