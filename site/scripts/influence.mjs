// 產生「勢力範圍圖」的資料：用 KataGo 算某一手下了之後，和那一方不下（虛手）相比，每個交叉點最後歸誰。
// node scripts/influence.mjs <棋譜.sgf> <第幾手> <輸出.json> <katago 執行檔> <模型.bin.gz> <分析設定.cfg>
// 文章用 <InfluenceBoard data={…} /> 顯示。數值 100＝幾乎確定是黑，-100＝幾乎確定是白。
import { readFileSync, writeFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';

const [sgf, nth, out, katago, model, cfg] = process.argv.slice(2);
if (!cfg) throw new Error('用法：node scripts/influence.mjs 棋譜 第幾手 輸出 katago 模型 設定');
const L = 'ABCDEFGHJKLMNOPQRST', n = Number(nth), text = readFileSync(sgf, 'utf8');
const moves = [...text.matchAll(/;\s*([BW])\[([a-s]{2})\]/g)].slice(0, n).map((m) => [m[1], L[m[2].charCodeAt(0) - 97] + (19 - (m[2].charCodeAt(1) - 97))]);
const komi = Number(text.match(/KM\[([\d.]+)\]/)?.[1] ?? 7.5), visits = 1200;
const ask = (id, list) => JSON.stringify({ id, moves: list, rules: 'chinese', komi, boardXSize: 19, boardYSize: 19, includeOwnership: true, maxVisits: visits });
const run = spawnSync(katago, ['analysis', '-config', cfg, '-model', model, '-override-config', 'numAnalysisThreads=1,numSearchThreadsPerAnalysisThread=6,reportAnalysisWinratesAs=BLACK'], { input: `${ask('played', moves)}\n${ask('passed', [...moves.slice(0, -1), [moves.at(-1)[0], 'pass']])}\n`, encoding: 'utf8' });
const got = Object.fromEntries(run.stdout.split('\n').filter(Boolean).map((l) => JSON.parse(l)).filter((d) => d.ownership).map((d) => [d.id, d.ownership.map((v) => Math.round(v * 100))]));
if (!got.played || !got.passed) throw new Error(run.stderr.slice(-500) || run.stdout.slice(-500));
writeFileSync(out, `${JSON.stringify({ engine: 'KataGo', model: model.split('/').at(-1), visits, moves: moves.map((m) => m.join(' ')), ...got })}\n`);
