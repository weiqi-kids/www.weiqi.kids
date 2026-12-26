// 依棋形找對局：棋譜打包格式、棋形的網址寫法、比對。瀏覽器、伺服器與匯入程式共用。
import { SIZE, type Move } from './go.ts';

export type Kind = 'go' | 'chess';
export interface Meta { b: string; w: string; r: string; e: string; d: string; u: string; s: string; n: number } // 黑（西洋棋為黑方）、白、結果、賽事、日期、網址、起始局面、手數
export interface Pack { meta: Meta[]; moves: Uint16Array }
export type Area = [x0: number, y0: number, x1: number, y1: number];
export interface Shape { cells: Uint8Array; area: Area } // 圍棋：361 格，0 空 1 黑 2 白
export interface Hit { index: number; at: number; area: Area | null }

// ── 每一手用 16 位元存：圍棋是位置加顏色，西洋棋是起點、終點、升變 ──
const PROMO = ' qrbn';
const sq = (s: string) => (8 - Number(s[1])) * 8 + s.charCodeAt(0) - 97;
const name = (n: number) => 'abcdefgh'[n % 8] + (8 - (n >> 3));
export const packGo = ([x, y, c]: Move) => (y * SIZE + x) | (c << 9);
export const unpackGo = (v: number): Move => [(v & 511) % SIZE, Math.floor((v & 511) / SIZE), (v >> 9) as 1 | 2];
export const packChess = (m: string) => sq(m) | (sq(m.slice(2)) << 6) | ((m[4] ? PROMO.indexOf(m[4]) : 0) << 12);
export const unpackChess = (v: number) => name(v & 63) + name((v >> 6) & 63) + PROMO[v >> 12].trim();
export const unpackMoves = (kind: Kind, moves: ArrayLike<number>): unknown[] => Array.from(moves, (v) => (kind === 'go' ? unpackGo(v) : unpackChess(v)));

// 一包：4 位元組的目錄長度、JSON 目錄（補空白到偶數）、所有手順接在一起。
export function writePack(games: { meta: Omit<Meta, 'n'>; moves: number[] }[]): Uint8Array {
  let json = JSON.stringify(games.map((g) => ({ ...g.meta, n: g.moves.length })));
  let head = new TextEncoder().encode(json);
  if (head.length % 2) { json += ' '; head = new TextEncoder().encode(json); }
  const moves = Uint16Array.from(games.flatMap((g) => g.moves)), out = new Uint8Array(4 + head.length + moves.byteLength);
  new DataView(out.buffer).setUint32(0, head.length, true);
  out.set(head, 4);
  out.set(new Uint8Array(moves.buffer), 4 + head.length);
  return out;
}
export function readPack(buf: ArrayBuffer): Pack {
  const n = new DataView(buf).getUint32(0, true);
  return { meta: JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))) as Meta[], moves: new Uint16Array(buf, 4 + n) };
}

// ── 範圍 ──
const EDGE = 3; // 離邊三路以內就一路延伸到邊，角和邊的棋形才完整
export function grow([x0, y0, x1, y1]: Area, by: number): Area {
  const low = (v: number) => (v - by <= EDGE ? 0 : v - by), high = (v: number) => (v + by >= SIZE - 1 - EDGE ? SIZE - 1 : v + by);
  return [low(x0), low(y0), high(x1), high(y1)];
}
export type Range = 'near' | 'wide' | 'all' | Area;
export function areaOf(stones: Iterable<number[]>, range: Range): Area {
  if (typeof range !== 'string') return range;
  const p = [...stones];
  if (range === 'all' || !p.length) return [0, 0, SIZE - 1, SIZE - 1];
  const xs = p.map((s) => s[0]), ys = p.map((s) => s[1]);
  return grow([Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)], range === 'near' ? 1 : 4);
}

// ── 網址：b、w 是棋子（同 SGF 的兩個字母），r 是範圍，fen 是西洋棋局面，q 是棋手或賽事 ──
const code = (p: number[]) => String.fromCharCode(97 + p[0], 97 + p[1]);
const points = (s: string) => (/^([a-s]{2})*$/.test(s) ? (s.match(/../g) ?? []).map((t) => [t.charCodeAt(0) - 97, t.charCodeAt(1) - 97]) : null);
export function goQuery(stones: Iterable<[string, number]>, range: Range): URLSearchParams {
  const of = (c: number) => [...stones].filter((s) => s[1] === c).map((s) => code(s[0].split(',').map(Number))).join('');
  return new URLSearchParams({ game: 'go', b: of(1), w: of(2), r: typeof range === 'string' ? range : range.join('.') });
}
export function readGoQuery(q: URLSearchParams): { stones: Move[]; range: Range } | null {
  const b = points(q.get('b') ?? ''), w = points(q.get('w') ?? ''), r = q.get('r') ?? 'near';
  if (!b || !w) return null;
  const stones = [...b.map((p) => [...p, 1]), ...w.map((p) => [...p, 2])] as Move[];
  if (new Set(stones.map(([x, y]) => y * SIZE + x)).size !== stones.length) return null;
  if (r === 'near' || r === 'wide' || r === 'all') return { stones, range: r };
  const a = /^\d+(\.\d+){3}$/.test(r) ? (r.split('.').map(Number) as Area) : null;
  return a && a[0] <= a[2] && a[1] <= a[3] && a[2] < SIZE && a[3] < SIZE ? { stones, range: a } : null;
}
export function shapeOf(stones: Move[], range: Range): Shape {
  const cells = new Uint8Array(SIZE * SIZE);
  for (const [x, y, c] of stones) cells[y * SIZE + x] = c;
  return { cells, area: areaOf(stones, range) };
}
export function stonesIn({ cells, area: [x0, y0, x1, y1] }: Shape): number {
  let n = 0;
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) if (cells[y * SIZE + x]) n++;
  return n;
}
// 從一個局面去找：以最後一手為中心框出一塊。
export const around = ([x, y]: number[]): Area => grow([x, y, x, y], 4);

// ── 圍棋比對：八個方向乘上黑白對調，同時記每個方向還差幾格 ──
const NEAR = new Int16Array(SIZE * SIZE * 4).fill(-1);
for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) [[1, 0], [-1, 0], [0, 1], [0, -1]].forEach(([a, b], i) => {
  if (x + a >= 0 && x + a < SIZE && y + b >= 0 && y + b < SIZE) NEAR[(y * SIZE + x) * 4 + i] = (y + b) * SIZE + x + a;
});
const turn = (x: number, y: number, t: number) => { if (t & 1) x = SIZE - 1 - x; if (t & 2) y = SIZE - 1 - y; return t & 4 ? [y, x] : [x, y]; };

export function goMatcher(shape: Shape) {
  const [x0, y0, x1, y1] = shape.area, seen = new Set<string>(), areas: Area[] = [], base: number[] = [], need: number[][] = []; // need：每個方向要有的棋子 [位置, 顏色, …]
  const touch: number[][] = Array.from({ length: SIZE * SIZE }, () => []); // 每格：[方向, 應該是什麼, …]
  for (let v = 0; v < 16; v++) {
    const want: [number, number][] = [], swap = v >= 8;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const [a, b] = turn(x, y, v & 7), c = shape.cells[y * SIZE + x];
      want.push([b * SIZE + a, c && swap ? 3 - c : c]);
    }
    const id = want.map((w) => w[0] * 3 + w[1]).sort((a, b) => a - b).join();
    if (seen.has(id)) continue; // 對稱的形不重複比
    seen.add(id);
    const n = areas.length, p = turn(x0, y0, v & 7), q = turn(x1, y1, v & 7);
    areas.push([Math.min(p[0], q[0]), Math.min(p[1], q[1]), Math.max(p[0], q[0]), Math.max(p[1], q[1])]);
    base.push(want.filter((w) => w[1]).length);
    need.push(want.filter((w) => w[1]).flat());
    for (const [at, c] of want) touch[at].push(n, c);
  }
  const lists = touch.map((t) => Uint8Array.from(t)), miss = new Int16Array(base.length), board = new Uint8Array(SIZE * SIZE);
  const mark = new Int32Array(SIZE * SIZE), stack = new Int16Array(SIZE * SIZE);
  let stamp = 0;
  const set = (p: number, c: number) => {
    const old = board[p], t = lists[p];
    board[p] = c;
    for (let i = 0; i < t.length; i += 2) miss[t[i]] += (t[i + 1] === old ? 1 : 0) - (t[i + 1] === c ? 1 : 0);
  };
  // 整塊沒有氣就提掉。
  const capture = (p: number) => {
    const c = board[p];
    let n = 1;
    stamp++; stack[0] = p; mark[p] = stamp;
    for (let i = 0; i < n; i++) for (let k = stack[i] * 4, e = k + 4; k < e; k++) {
      const q = NEAR[k];
      if (q < 0 || mark[q] === stamp) continue;
      if (!board[q]) return;
      if (board[q] === c) { mark[q] = stamp; stack[n++] = q; }
    }
    for (let i = 0; i < n; i++) set(stack[i], 0);
  };
  // 先看這盤有沒有在那些點下過那些顏色；沒有就不必重放整盤，省掉大部分的計算。
  const played = new Uint8Array(SIZE * SIZE);
  const possible = (moves: Uint16Array, from: number, to: number) => {
    played.fill(0);
    for (let i = from; i < to; i++) played[moves[i] & 511] |= moves[i] >> 9;
    next: for (const n of need) {
      for (let i = 0; i < n.length; i += 2) if (!(played[n[i]] & n[i + 1])) continue next;
      return true;
    }
    return false;
  };
  // 第一次出現的手數；沒有就回傳 null。
  return (moves: Uint16Array, from: number, to: number): { at: number; area: Area } | null => {
    if (!possible(moves, from, to)) return null;
    board.fill(0); miss.set(base);
    for (let i = from; i < to; i++) {
      const p = moves[i] & 511, c = moves[i] >> 9;
      set(p, c);
      for (let k = p * 4, e = k + 4; k < e; k++) { const q = NEAR[k]; if (q >= 0 && board[q] === 3 - c) capture(q); }
      for (let v = 0; v < miss.length; v++) if (!miss[v]) return { at: i - from + 1, area: areas[v] };
    }
    return null;
  };
}

// ── 西洋棋比對：棋子位置與輪到誰都相同 ──
const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w';
export function readFen(fen: string): { cells: Uint8Array; black: boolean } | null {
  const [rows, side] = fen.trim().split(/\s+/), cells = new Uint8Array(64);
  const lines = rows?.split('/') ?? [];
  if (lines.length !== 8 || (side !== 'w' && side !== 'b')) return null;
  for (let y = 0; y < 8; y++) {
    let x = 0;
    for (const ch of lines[y]) {
      if (/[1-8]/.test(ch)) x += Number(ch);
      else if (/[prnbqk]/i.test(ch) && x < 8) cells[y * 8 + x++] = ch.charCodeAt(0);
      else return null;
    }
    if (x !== 8) return null;
  }
  return { cells, black: side === 'b' };
}
export function chessMatcher(fen: string) {
  const want = readFen(fen);
  if (!want) return null;
  const opening = readFen(START)!, board = new Uint8Array(64);
  return (moves: Uint16Array, from: number, to: number, start: string): { at: number; area: null } | null => {
    const s = start ? readFen(start) : opening;
    if (!s) return null;
    board.set(s.cells);
    let miss = 0, black = s.black;
    for (let i = 0; i < 64; i++) if (board[i] !== want.cells[i]) miss++;
    const set = (p: number, c: number) => { miss += (board[p] === want.cells[p] ? 1 : 0) - (c === want.cells[p] ? 1 : 0); board[p] = c; };
    if (!miss && black === want.black) return { at: 0, area: null };
    for (let i = from; i < to; i++) {
      const a = moves[i] & 63, b = (moves[i] >> 6) & 63, promo = moves[i] >> 12, piece = board[a], type = piece | 32;
      if (type === 112 && a % 8 !== b % 8 && !board[b]) set((a & 56) | (b & 7), 0); // 吃過路兵
      if (type === 107 && Math.abs(a - b) === 2) { const rook = b > a ? b + 1 : b - 2; set(b > a ? b - 1 : b + 1, board[rook]); set(rook, 0); } // 王車易位
      set(b, promo ? PROMO.charCodeAt(promo) - (piece < 97 ? 32 : 0) : piece);
      set(a, 0);
      black = !black;
      if (!miss && black === want.black) return { at: i - from + 1, area: null };
    }
    return null;
  };
}

// ── 掃一包：從第 skip 盤開始，找滿 limit 盤就停；next 是下次開始的位置，掃完是 -1 ──
export type Match = (moves: Uint16Array, from: number, to: number, start: string) => { at: number; area: Area | null } | null;
export function scan(pack: Pack, match: Match | null, text: string, skip: number, limit: number): { hits: Hit[]; next: number } {
  const hits: Hit[] = [], words = text.toLowerCase().split(/\s+/).filter(Boolean);
  let from = 0;
  for (let i = 0; i < pack.meta.length; i++) {
    const m = pack.meta[i], to = from + m.n;
    if (i >= skip) {
      if (hits.length >= limit) return { hits, next: i };
      const line = words.length ? `${m.b} ${m.w} ${m.e} ${m.d}`.toLowerCase() : '';
      if (words.every((x) => line.includes(x))) {
        const r = match ? match(pack.moves, from, to, m.s) : { at: m.n, area: null };
        if (r) hits.push({ index: i, ...r });
      }
    }
    from = to;
  }
  return { hits, next: -1 };
}
