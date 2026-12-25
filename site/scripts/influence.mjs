// 產生「勢力範圍圖」的資料：用 KataGo 比較「下了這一手」和「這一手不下（虛手）」，每個交叉點最後歸誰。
// 完整流程見 docs/agents/influence-sop.md。
//
// pnpm influence --sgf <棋譜.sgf> --move <第幾手> --source <棋譜來源網址> --id <代號> [--area M8-T13 --area K17-T19]
//
// 第一次執行會下載 KataGo 和模型到 ~/.cache/weiqi-katago（約 140 MB），之後直接用。
// 輸出 src/data/influence/<代號>.json。數值 100＝幾乎確定是黑，-100＝幾乎確定是白。
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync, chmodSync } from 'node:fs';
import { execFileSync, spawnSync } from 'node:child_process';
import { availableParallelism, homedir } from 'node:os';
import { join } from 'node:path';
import { parseArgs } from 'node:util';

const { values: o } = parseArgs({ args: process.argv.slice(2).filter((a) => a !== '--'), options: { sgf: { type: 'string' }, move: { type: 'string' }, source: { type: 'string' }, id: { type: 'string' }, area: { type: 'string', multiple: true, default: [] } } });
const n = Number(o.move);
if (!o.sgf || !(n > 0) || !/^https?:\/\//.test(o.source ?? '') || !/^[a-z0-9-]+$/.test(o.id ?? '')) throw new Error('用法：pnpm influence --sgf 棋譜 --move 第幾手 --source 來源網址 --id 英文代號 [--area M8-T13]');
const badArea = o.area.find((a) => !/^[A-HJ-T]\d{1,2}-[A-HJ-T]\d{1,2}$/.test(a));
if (badArea) throw new Error(`範圍寫法是「左下角-右上角」，例：M8-T13。看不懂：${badArea}`);

const L = 'ABCDEFGHJKLMNOPQRST', text = readFileSync(o.sgf, 'utf8');
if (/\b(AB|AW)\[/.test(text)) throw new Error('這份棋譜有預先擺好的棋子（讓子或殘局），目前不支援。');
if (/SZ\[(?!19\])/.test(text)) throw new Error('目前只支援 19 路。');
if (/\)\s*\(/.test(text)) throw new Error('這份棋譜有變化圖，請先存成只有實戰手順的檔案。');
const all = [...text.matchAll(/;\s*([BW])\[([a-s]{2})\]/g)].map((m) => [m[1], L[m[2].charCodeAt(0) - 97] + (19 - (m[2].charCodeAt(1) - 97))]);
if (all.length < n) throw new Error(`棋譜只有 ${all.length} 手。`);
const moves = all.slice(0, n), tag = (k) => text.match(new RegExp(`\\b${k}\\[([^\\]]*)\\]`))?.[1] ?? '';
console.log(`黑 ${tag('PB')}　白 ${tag('PW')}　${tag('DT')}　${tag('RE')}`);
console.log(`第 ${n} 手：${moves[n - 1][0] === 'B' ? '黑' : '白'} ${moves[n - 1][1]}（前一手 ${moves[n - 2]?.[1] ?? '無'}，下一手 ${all[n]?.[1] ?? '無'}）← 先和第二個來源核對`);

const VERSION = 'v1.19.0', MODEL = 'kata1-b18c384nbt-s9996604416-d4316597426';
const home = join(homedir(), '.cache', 'weiqi-katago'), bin = join(home, VERSION, 'katago'), net = join(home, `${MODEL}.bin.gz`);
const get = (url, to) => { console.log(`下載 ${url}`); execFileSync('curl', ['-fsSL', '-o', `${to}.part`, url], { stdio: 'inherit' }); renameSync(`${to}.part`, to); };
mkdirSync(join(home, VERSION), { recursive: true });
if (!existsSync(bin)) {
  const zip = join(home, 'katago.zip');
  get(`https://github.com/lightvector/KataGo/releases/download/${VERSION}/katago-${VERSION}-eigenavx2-linux-x64.zip`, zip);
  execFileSync('unzip', ['-qo', zip, '-d', join(home, VERSION)]);
  chmodSync(bin, 0o755);
}
if (!existsSync(net)) get(`https://media.katagotraining.org/uploaded/networks/models/kata1/${MODEL}.bin.gz`, net);

// 每次搜尋的結果會有出入，所以分開算四次取平均，並印出四次的範圍。
const RUNS = 4, visits = 400, komi = Number(tag('KM')) || 7.5, rules = /japan|korea/i.test(tag('RU')) ? 'japanese' : 'chinese';
const ask = (id, list) => JSON.stringify({ id, moves: list, rules, komi, boardXSize: 19, boardYSize: 19, includeOwnership: true, maxVisits: visits });
const threads = Math.max(1, availableParallelism() - 1), runs = [];
for (let i = 1; i <= RUNS; i++) {
  console.log(`計算 ${i}/${RUNS}`);
  const run = spawnSync(bin, ['analysis', '-config', join(home, VERSION, 'analysis_example.cfg'), '-model', net, '-override-config', `numAnalysisThreads=1,numSearchThreadsPerAnalysisThread=${threads},reportAnalysisWinratesAs=BLACK,logDir=${join(home, 'logs')}`],
    { input: `${ask('played', moves)}\n${ask('passed', [...moves.slice(0, -1), [moves[n - 1][0], 'pass']])}\n`, encoding: 'utf8', cwd: home, maxBuffer: 1 << 26 });
  const got = Object.fromEntries((run.stdout ?? '').split('\n').filter((l) => l.startsWith('{')).map((l) => JSON.parse(l)).filter((d) => d.ownership).map((d) => [d.id, d]));
  if (!got.played || !got.passed) throw new Error(`KataGo 沒有算出結果：${(run.stderr || run.stdout || String(run.error)).slice(-500)}`);
  runs.push(got);
}
const mean = (list) => list.reduce((a, b) => a + b, 0) / list.length;
const played = runs[0].played.ownership.map((_, i) => mean(runs.map((r) => r.played.ownership[i])));
const passed = runs[0].passed.ownership.map((_, i) => mean(runs.map((r) => r.passed.ownership[i])));
const side = (v) => (Math.abs(v) < 0.5 ? '相當' : `${v > 0 ? '黑' : '白'} ${Math.abs(v).toFixed(1)}`);
const say = (list) => `${side(mean(list))}（${side(Math.min(...list))}～${side(Math.max(...list))}）`;
console.log(`\n下了之後，黑棋勝率 ${runs.map((r) => Math.round(r.played.rootInfo.winrate * 100)).join('、')}%（KataGo 四次評估）`);
for (const a of o.area) {
  const [[x0, y1], [x1, y0]] = a.split('-').map((s) => [L.indexOf(s[0]), 19 - Number(s.slice(1))]);
  const sum = (v) => { let t = 0; for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) t += v[y * 19 + x]; return t; };
  const p = runs.map((r) => sum(r.passed.ownership)), q = runs.map((r) => sum(r.played.ownership));
  console.log(`${a} 多幾目　不下：${say(p)}　下了：${say(q)}　差別：${say(q.map((v, i) => v - p[i]))}`);
}
mkdirSync('src/data/influence', { recursive: true });
const out = `src/data/influence/${o.id}.json`, whole = (v) => v.map((x) => Math.round(x * 100));
writeFileSync(out, `${JSON.stringify({ engine: 'KataGo', model: MODEL, visits, runs: RUNS, source: o.source, moves: moves.map((m) => m.join(' ')), played: whole(played), passed: whole(passed) })}\n`);
console.log(`\n已寫入 ${out}`);
