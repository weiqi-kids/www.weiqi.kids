// 把文章裡用文字排的棋盤（. ● ○）和 0／1 特徵平面，建置時畫成棋盤圖。
// 文字棋盤在手機上放不下會被切掉；圖會跟著寬度縮放，永遠整盤看得到。
// 只轉「整段都是棋盤」的程式碼區塊；混有指令或其他輸出的維持原樣。
import { visit } from 'unist-util-visit';

const LETTERS = 'ABCDEFGHJKLMNOPQRST';
const HEAD = /^\s*(?:[A-T] ){4,}[A-T](?:\s+(?:[A-T] ){4,}[A-T])*\s*$/;
// 開頭的 0 或 1 後面只隔一格、又接 0／1 時，是資料不是列號。
const GRID = /(?:(?<=^|\s)(\d{2}|[2-9]|1(?=\s{2}|\s[.●○╋★]))\s+)?((?:[.●○╋★01] ){4,}[.●○╋★01])(?=\s|$)(?:\s{1,2}\d{1,2}(?=\s*$))?/g;
const GAP = 20;

const h = (tagName, properties, ...children) => ({ type: 'element', tagName, properties, children });
const text = (value) => ({ type: 'text', value });

// 讀成一組一組的棋盤；有看不懂的行就回傳 null。
export function readBoards(source) {
  const sets = [];
  let now = null, titles = [], head = false, gap = false;
  for (const line of source.split('\n')) {
    if (!line.trim()) { now = null; head = gap = false; continue; }
    if (HEAD.test(line)) { if (!now) head = true; continue; }
    if (/^\s*(\.\.\.|…)\s*$/.test(line)) { gap = true; if (now) now.cut = true; continue; }
    const found = [...line.matchAll(GRID)];
    if (!found.length) {
      const t = line.trim();
      if (!/[:：]\s*$/.test(t)) return null;
      titles = t.split(/\s{2,}/).map((x) => x.replace(/[:：]$/, ''));
      now = null; head = gap = false;
      continue;
    }
    if (!now || now.boards.length !== found.length) {
      now = { boards: found.map((_, i) => ({ title: titles[i] ?? '', rows: [] })), notes: [], head, cut: false };
      sets.push(now);
      titles = [];
    }
    if (gap) { now.skipped = true; now.cut = false; gap = false; }
    found.forEach((m, i) => now.boards[i].rows.push({ label: m[1] ?? '', cells: m[2].split(' ') }));
    const note = line.replace(GRID, ' ').replace(/->|→|\+|←/g, ' ').trim();
    if (note) now.notes.push({ row: found[0][1] ?? '', text: note });
  }
  const ok = sets.length && sets.every((s) => s.boards.every((b) => b.rows.length >= 3 && b.rows.every((r) => r.cells.length === b.rows[0].cells.length)));
  return ok ? sets : null;
}

function draw(board, { head, cut, skipped }, en) {
  const n = board.rows[0].cells.length;
  let rows = board.rows, open = cut;
  // 中間用「...」省略、頭尾都有的棋盤，補回完整的橫排。
  if (skipped && Number(rows[0].label) === n && Number(rows.at(-1).label) === 1) {
    rows = Array.from({ length: n }, (_, i) => rows.find((r) => Number(r.label) === n - i) ?? { label: String(n - i), cells: Array(n).fill('.') });
    open = false;
  } else if (n === 19 && Number(rows.at(-1).label) > 1) open = true;
  const flat = rows.flatMap((r) => r.cells), plane = flat.every((c) => c === '0' || c === '1');
  const named = rows.some((r) => r.label), left = named ? GAP * 1.75 : GAP * 0.75, top = head ? GAP * 1.6 : GAP * 0.75;
  const x = (c) => left + c * GAP, y = (r) => top + r * GAP, w = x(n - 1) + GAP * 0.75, bottom = y(rows.length - 1) + GAP * (open ? 0.5 : 0), high = bottom + (open ? 0 : GAP * 0.75);
  const out = [h('rect', { className: [plane ? 'plane' : 'wood'], width: w, height: high })];
  if (!plane) {
    let d = rows.map((_, r) => `M${x(0)} ${y(r)}H${x(n - 1)}`).join('');
    for (let c = 0; c < n; c++) d += `M${x(c)} ${y(0)}V${bottom}`;
    out.push(h('path', { className: ['grid'], d }));
  }
  const label = (tx, ty, t, cls) => h('text', { className: [cls], x: tx, y: ty, 'text-anchor': 'middle', dy: '0.35em' }, text(t));
  if (head) for (let c = 0; c < n; c++) out.push(label(x(c), GAP * 0.65, LETTERS[c], 'name'));
  const said = { '●': [], '○': [], '★': [], 1: [] };
  rows.forEach((r, i) => {
    if (r.label) out.push(label(GAP * 0.72, y(i), r.label, 'name'));
    r.cells.forEach((v, c) => {
      const star = n === 19 && [3, 9, 15].includes(c) && [4, 10, 16].includes(Number(r.label));
      if (v === '╋' || (v === '.' && star)) out.push(h('circle', { className: ['star'], cx: x(c), cy: y(i), r: 2.2 }));
      if (v === '●' || v === '○') out.push(h('circle', { className: [v === '●' ? 'black' : 'white'], cx: x(c), cy: y(i), r: 9.2 }));
      if (v === '★') out.push(h('circle', { className: ['black'], cx: x(c), cy: y(i), r: 9.2 }), h('circle', { className: ['mark'], cx: x(c), cy: y(i), r: 4 }));
      if (v === '1') out.push(h('circle', { className: ['on'], cx: x(c), cy: y(i), r: 9.2 }));
      if (v === '0' || v === '1') out.push(label(x(c), y(i), v, v === '1' ? 'one' : 'zero'));
      said[v]?.push(head && r.label ? LETTERS[c] + r.label : en ? `row ${i + 1} column ${c + 1}` : `第 ${i + 1} 排第 ${c + 1} 格`);
    });
  });
  const list = (k, zh, eng) => said[k].length && `${en ? eng : zh} ${said[k].join(en ? ', ' : '、')}`;
  const parts = [list('●', '黑子', 'Black at'), list('○', '白子', 'White at'), list('★', '標記的黑子', 'Marked black stone at'), list('1', '數值為 1 的位置：', 'Ones at')].filter(Boolean);
  const alt = `${board.title ? `${board.title}${en ? ': ' : '：'}` : ''}${plane ? (en ? 'grid of zeros and ones. ' : '0 與 1 的方格。') : en ? 'Go board. ' : '圍棋棋盤。'}${parts.join(en ? '; ' : '；') || (en ? 'Empty board' : '空棋盤')}`;
  return h('figure', { className: ['text-board'], style: `--ratio: ${(w / high).toFixed(4)}; --wide: ${Math.min(34, (w / GAP) * 1.6).toFixed(1)}rem` },
    ...(board.title ? [h('figcaption', {}, text(board.title))] : []),
    h('svg', { className: ['goban'], viewBox: `0 0 ${w} ${high}`, role: 'img', 'aria-label': alt }, ...out));
}

export default function remarkBoards() {
  return (tree, file) => {
    const en = /[\\/]content[\\/]en[\\/]/.test(file?.path ?? '');
    visit(tree, 'code', (node, index, parent) => {
      if (node.lang || !parent) return;
      const sets = readBoards(node.value);
      if (!sets) return;
      const blocks = sets.flatMap((s) => {
        const notes = s.notes.map((n) => (n.row && !/[=★]/.test(n.text) ? (en ? `Row ${n.row}: ${n.text}` : `橫排 ${n.row}：${n.text}`) : n.text));
        return [...s.boards.map((b) => draw(b, s, en)), ...(notes.length ? [h('p', { className: ['board-note'] }, text(notes.join(en ? '; ' : '；')))] : [])];
      });
      parent.children[index] = { type: 'boards', children: [], data: { hName: 'div', hProperties: { className: ['text-boards'] }, hChildren: blocks } };
    });
  };
}
