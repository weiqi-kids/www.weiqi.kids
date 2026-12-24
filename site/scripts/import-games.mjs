#!/usr/bin/env node
// 匯入棋譜資料庫（找對局用）。圍棋讀 .sgf／.sgfs，西洋棋讀 .pgn，可以給檔案或資料夾。
//
//   pnpm games:import --id kata-g170 --game go --name "KataGo g170" --license CC0 \
//     --license-url https://… --url https://… --remote 資料夾或檔案…
//   pnpm games:import --remove kata-g170 --remote
//   pnpm games:import --list --remote
//
// 同一個 --id 再跑一次就是整批換掉。其他選項：--limit 盤數、--min 最少手數（預設 20）、
// --no-setup 跳過開局就擺好棋子的棋譜、--no-names 不存棋手名字、--encoding gb18030、--bucket 名稱。
import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseArgs, promisify } from 'node:util';
import { packChess, packGo, writePack } from '../src/lib/game-search.ts';
import { readPgn, readSgf } from '../src/lib/records.ts';

const PER_PACK = 1000, MANIFEST = 'games/index.json';
const { values: o, positionals } = parseArgs({ allowPositionals: true, options: {
  id: { type: 'string' }, game: { type: 'string' }, name: { type: 'string' }, license: { type: 'string' }, 'license-url': { type: 'string', default: '' }, url: { type: 'string', default: '' },
  limit: { type: 'string' }, min: { type: 'string', default: '20' }, 'no-setup': { type: 'boolean' }, 'no-names': { type: 'boolean' }, encoding: { type: 'string', default: 'utf-8' },
  bucket: { type: 'string', default: 'weiqi-kids-staging-uploads' }, remote: { type: 'boolean' }, local: { type: 'boolean' }, remove: { type: 'string' }, list: { type: 'boolean' },
} });
const die = (m) => { console.error(m); process.exit(1); };
if (Boolean(o.remote) === Boolean(o.local)) die('請指定 --remote（線上）或 --local（本機）。');

const run = promisify(execFile), dir = mkdtempSync(join(tmpdir(), 'games-'));
process.on('exit', () => rmSync(dir, { recursive: true, force: true }));
const r2 = (verb, key, ...rest) => run('npx', ['wrangler', 'r2', 'object', verb, `${o.bucket}/${key}`, o.remote ? '--remote' : '--local', '-c', 'wrangler.jsonc', ...rest], { maxBuffer: 1 << 26 });
async function manifest() {
  const file = join(dir, 'index.json');
  try { await r2('get', MANIFEST, '--file', file); } catch (e) {
    if (/does not exist|not found|NoSuchKey/i.test(`${e.stdout}${e.stderr}`)) return [];
    die(`讀不到目前的目錄，先停下來，沒有改任何東西。\n${e.stderr || e.message}`);
  }
  return JSON.parse(readFileSync(file, 'utf8'));
}
async function saveManifest(items) {
  const file = join(dir, 'next.json');
  writeFileSync(file, JSON.stringify(items));
  await r2('put', MANIFEST, '--file', file, '--content-type', 'application/json');
}
async function each(n, job) { // 線上同時 6 個；本機資料庫一次只能寫一個
  let i = 0;
  await Promise.all(Array.from({ length: o.local ? 1 : 6 }, async () => { while (i < n) await job(i++); }));
}
const drop = (c) => each(c.packs, (n) => r2('delete', `games/${c.id}/${c.version}/${n}.bin`));

const now = await manifest();
if (o.list) { console.table(now.map(({ id, game, name, license, count }) => ({ id, game, name, license, count }))); process.exit(); }
if (o.remove) {
  const old = now.find((c) => c.id === o.remove) ?? die(`沒有 ${o.remove}`);
  await saveManifest(now.filter((c) => c !== old));
  await drop(old);
  console.log(`已移除 ${old.name}（${old.count} 盤）`);
  process.exit();
}

if (!/^[a-z0-9-]{1,40}$/.test(o.id ?? '')) die('--id 只能用小寫英文、數字和減號。');
if (o.game !== 'go' && o.game !== 'chess') die('--game 要是 go 或 chess。');
if (!o.name || !o.license) die('--name 和 --license 要寫，頁面上會標出來源與授權。');
if (!positionals.length) die('請給棋譜檔案或資料夾。');

const wanted = o.game === 'go' ? /\.sgfs?$/i : /\.pgn$/i;
const walk = (p) => (statSync(p).isDirectory() ? readdirSync(p).sort().flatMap((f) => walk(join(p, f))) : wanted.test(p) ? [p] : []);
const files = positionals.flatMap(walk);
if (!files.length) die('找不到棋譜檔案。');
const decoder = new TextDecoder(o.encoding, { fatal: true });
const limit = Number(o.limit ?? Infinity), min = Number(o.min), seen = new Set(), games = [], skipped = { 讀不出來: 0, 手數太少: 0, 重複: 0, 開局有擺子: 0 };
const tidy = (s = '') => (s === '?' || /^[?.]+$/.test(s) ? '' : s.replace(/\\(.)/gs, '$1').replace(/\s+/g, ' ').trim().slice(0, 80));
const readers = {
  go: { split: /(?=^\s*\(\s*;)/m, read: readSgf, pack: packGo, tag: (t, k) => new RegExp(`(?:^|[^A-Z])${k}\\[((?:\\\\.|[^\\]\\\\])*)\\]`, 's').exec(t)?.[1], keys: { b: 'PB', w: 'PW', r: 'RE', e: 'EV', d: 'DT' }, setup: (t) => /A[BW]\s*\[/.test(t.split(/;\s*[BW]\s*\[/)[0]) },
  chess: { split: /(?=^\[Event )/m, read: readPgn, pack: packChess, tag: (t, k) => new RegExp(`^\\[${k} "((?:\\\\.|[^"])*)"\\]`, 'm').exec(t)?.[1], keys: { b: 'Black', w: 'White', r: 'Result', e: 'Event', d: 'Date' }, setup: (t) => /^\[FEN /m.test(t) },
}[o.game];

for (const f of files) {
  if (games.length >= limit) break;
  let text;
  try { text = decoder.decode(readFileSync(f)); } catch { die(`${f} 不是 ${o.encoding} 編碼，請用 --encoding 指定（例如 gb18030、big5）。`); }
  for (const one of text.split(readers.split)) {
    if (games.length >= limit) break;
    if (!one.trim()) continue;
    if (o['no-setup'] && readers.setup(one)) { skipped.開局有擺子++; continue; }
    const r = readers.read(one);
    if (!r) { skipped.讀不出來++; continue; }
    if (r.moves.length < min) { skipped.手數太少++; continue; }
    const moves = r.moves.map(readers.pack), hash = createHash('sha1').update(r.start + moves.join()).digest('base64');
    if (seen.has(hash)) { skipped.重複++; continue; }
    seen.add(hash);
    const get = (k) => tidy(readers.tag(one, readers.keys[k])), names = o['no-names'] ? { b: '', w: '' } : { b: get('b'), w: get('w') };
    const site = o.game === 'chess' ? readers.tag(one, 'Site') ?? '' : '';
    games.push({ meta: { ...names, r: get('r'), e: get('e'), d: get('d') || tidy(readers.tag(one, 'UTCDate')), u: !o['no-names'] && /^https:\/\/\S+$/.test(site) ? site : '', s: r.start }, moves });
  }
}
console.log(`讀到 ${games.length} 盤，略過`, skipped);
if (!games.length) die('沒有可以匯入的棋譜。');

const packs = Array.from({ length: Math.ceil(games.length / PER_PACK) }, (_, n) => writePack(games.slice(n * PER_PACK, (n + 1) * PER_PACK)));
const digest = createHash('sha1');
packs.forEach((p) => digest.update(p));
const next = { id: o.id, game: o.game, name: o.name, license: o.license, licenseUrl: o['license-url'], url: o.url, count: games.length, packs: packs.length, version: digest.digest('hex').slice(0, 10) };
await each(packs.length, async (n) => {
  const file = join(dir, `${n}.bin`);
  writeFileSync(file, packs[n]);
  await r2('put', `games/${next.id}/${next.version}/${n}.bin`, '--file', file, '--content-type', 'application/octet-stream');
});
const old = now.find((c) => c.id === next.id);
await saveManifest([...now.filter((c) => c !== old), next]);
if (old && old.version !== next.version) await drop(old);
console.log(`完成：${next.name}，${next.count} 盤，${packs.length} 包，共 ${(packs.reduce((n, p) => n + p.length, 0) / 1e6).toFixed(1)} MB。線上最慢 1 分鐘後看得到。`);
