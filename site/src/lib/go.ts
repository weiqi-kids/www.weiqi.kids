// 圍棋規則與棋盤繪製：瀏覽器與伺服器共用。座標 0 起算，1 黑 2 白。
export const SIZE = 19;
export type Point = number[];
export type Move = [x: number, y: number, color: 1 | 2];
export type Board = Map<string, number>;

export const key = (p: Point) => `${p[0]},${p[1]}`;
const near = ([x, y]: Point) => [[x + 1, y], [x - 1, y], [x, y + 1], [x, y - 1]].filter(([a, b]) => a >= 0 && b >= 0 && a < SIZE && b < SIZE);

export function group(b: Board, p: Point) {
  const stack = [p], seen = new Set([key(p)]), color = b.get(key(p));
  let free = false;
  while (stack.length) for (const n of near(stack.pop()!)) {
    const c = b.get(key(n));
    if (!c) free = true;
    else if (c === color && !seen.has(key(n))) { seen.add(key(n)); stack.push(n); }
  }
  return { seen, free };
}

// 下一手後的棋盤；不能下（有子、沒有氣）回傳 null。
export function play(b: Board, [x, y, color]: Move): Board | null {
  if (b.has(key([x, y]))) return null;
  const next = new Map(b).set(key([x, y]), color);
  for (const n of near([x, y])) if (next.get(key(n)) === 3 - color) {
    const g = group(next, n);
    if (!g.free) g.seen.forEach((k) => next.delete(k));
  }
  return group(next, [x, y]).free ? next : null;
}

const same = (a: Board, b: Board) => a.size === b.size && [...a].every(([k, c]) => b.get(k) === c);

// 依序下完，回傳每一步後的棋盤（第 0 個是開局）；有不合法的手或立刻提回劫就回傳 null。
export function replay(moves: Move[], start: Board = new Map()): Board[] | null {
  const boards = [start];
  for (const m of moves) {
    const next = play(boards[boards.length - 1], m);
    if (!next || (boards.length > 1 && same(next, boards[boards.length - 2]))) return null;
    boards.push(next);
  }
  return boards;
}

// 只問整盤合不合法，規則同 replay；匯入上萬盤棋譜時用，快很多。
export function legal(moves: Move[]): boolean {
  const board = new Uint8Array(SIZE * SIZE), at = (p: Point) => p[1] * SIZE + p[0];
  // 沒有氣時回傳整塊，有氣回傳 null。
  const dead = (p: Point) => {
    const c = board[at(p)], stones = [p], seen = new Set([at(p)]);
    for (let i = 0; i < stones.length; i++) for (const n of near(stones[i])) {
      const q = at(n);
      if (!board[q]) return null;
      if (board[q] === c && !seen.has(q)) { seen.add(q); stones.push(n); }
    }
    return stones;
  };
  let before = -1, took = -1; // 上一手的位置，與它剛好只提一子時的那一點
  for (const m of moves) {
    const p = at(m), gone: number[] = [];
    if (board[p]) return false;
    board[p] = m[2];
    for (const n of near(m)) if (board[at(n)] === 3 - m[2]) dead(n)?.forEach((s) => { board[at(s)] = 0; gone.push(at(s)); });
    if (!gone.length && dead(m)) return false;
    if (gone.length === 1 && gone[0] === before && took === p) return false; // 立刻提回劫
    before = p; took = gone.length === 1 ? gone[0] : -1;
  }
  return true;
}

// 表單送來的手順：格式與規則都對才收。
export function parseMoves(json: string): Move[] | null {
  let v: unknown;
  try { v = JSON.parse(json); } catch { return null; }
  if (!Array.isArray(v) || v.length > 500) return null;
  const ok = v.every((m) => Array.isArray(m) && m.length === 3 && [m[0], m[1]].every((n) => Number.isInteger(n) && n >= 0 && n < SIZE) && (m[2] === 1 || m[2] === 2));
  return ok && replay(v as Move[]) ? (v as Move[]) : null;
}

export const UNIT = 38;
export const pointName = ([x, y]: Point) => `${'ABCDEFGHJKLMNOPQRST'[x]}${SIZE - y}`;
// 變化圖的手數：每顆還在棋盤上的子標它是第幾手；被提走的另外列出。
export function numbered(moves: Move[], after: number, board: Board) {
  const on = new Map<string, number>(), gone: number[] = [];
  moves.forEach((m, i) => { if (i >= after) { const old = on.get(key(m)); if (old) gone.push(old); on.set(key(m), i - after + 1); } else on.delete(key(m)); });
  for (const [k, n] of on) if (!board.has(k)) { on.delete(k); gone.push(n); }
  return { on, gone: gone.sort((a, b) => a - b) };
}
const text = (x: number, y: number, s: string, cls: string) => `<text class="num ${cls}" x="${x}" y="${y}" font-size="${s.length > 2 ? 18 : 25}">${s}</text>`;
export interface Vote { at: Point; pct: number }
export function boardSvg(b: Board, { last, mark, cursor, numbers, votes, pick }: { last?: Point; mark?: Point; cursor?: Point; numbers?: Map<string, number>; votes?: Vote[]; pick?: Point } = {}) {
  const at = (n: number) => (n + 1) * UNIT;
  let lines = '';
  for (let i = 0; i < SIZE; i++) lines += `M${at(0)} ${at(i)}H${at(SIZE - 1)}M${at(i)} ${at(0)}V${at(SIZE - 1)}`;
  let s = `<rect class="wood" width="760" height="760"/><path class="grid" d="${lines}"/>`;
  for (const x of [3, 9, 15]) for (const y of [3, 9, 15]) s += `<circle class="star" cx="${at(x)}" cy="${at(y)}" r="4"/>`;
  b.forEach((c, k) => { const [x, y] = k.split(',').map(Number); s += `<circle class="${c === 1 ? 'black' : 'white'}" cx="${at(x)}" cy="${at(y)}" r="17.5"/>`; });
  if (mark && b.has(key(mark))) s += `<circle class="mark" cx="${at(mark[0])}" cy="${at(mark[1])}" r="7"/>`;
  numbers?.forEach((n, k) => { const [x, y] = k.split(',').map(Number); s += text(at(x), at(y), String(n), b.get(k) === 1 ? 'on-dark' : 'on-light'); });
  votes?.forEach((v, i) => { const [x, y] = v.at.map(at); s += `<circle class="vote${i ? '' : ' top'}" cx="${x}" cy="${y}" r="18"/>${text(x, y, String(v.pct), 'on-dark')}`; });
  if (pick) s += `<circle class="pick" cx="${at(pick[0])}" cy="${at(pick[1])}" r="${votes ? 21 : 14}"/>`;
  if (last && !numbers?.size && b.has(key(last))) s += `<circle class="last" cx="${at(last[0])}" cy="${at(last[1])}" r="19"/>`;
  if (cursor) s += `<rect class="cursor" x="${at(cursor[0]) - 17}" y="${at(cursor[1]) - 17}" width="34" height="34"/>`;
  return s;
}
