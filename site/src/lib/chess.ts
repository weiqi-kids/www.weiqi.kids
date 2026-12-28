// 西洋棋規則與棋盤繪製：瀏覽器與伺服器共用。手順用起點加終點（e2e4），升變再加一個字母（e7e8q）。
import { Chess, type Move, type Square } from 'chess.js';
export const MAX_MOVES = 300;

const squareAt = ([x, y]: number[]) => `${'abcdefgh'[x]}${8 - y}` as Square;
const pointOf = (s: string) => ['abcdefgh'.indexOf(s[0]), 8 - Number(s[1])];

// 起始局面；空白是開局。局面不合規則（少了王、輪到的一方能直接吃王）回傳 null。
export function openAt(start: string): Chess | null {
  try {
    const c = start ? new Chess(start) : new Chess();
    const waiting = c.turn() === 'w' ? 'b' : 'w';
    return c.findPiece({ type: 'k', color: waiting }).some((k) => c.isAttacked(k, c.turn())) ? null : c;
  } catch { return null; }
}

export function replayChess(moves: string[], start = ''): { board: Chess; played: Move[] } | null {
  const board = openAt(start), played: Move[] = [];
  if (!board) return null;
  try {
    for (const m of moves) {
      const move = board.move({ from: m.slice(0, 2), to: m.slice(2, 4), promotion: m[4] });
      if (move.lan !== m) return null;
      played.push(move);
    }
  } catch { return null; }
  return { board, played };
}

export function parseChess(json: string, start = ''): string[] | null {
  let v: unknown;
  try { v = JSON.parse(json); } catch { return null; }
  if (!Array.isArray(v) || v.length > MAX_MOVES || !v.every((m) => typeof m === 'string' && /^[a-h][1-8][a-h][1-8][qrbn]?$/.test(m))) return null;
  return replayChess(v as string[], start) ? (v as string[]) : null;
}

// 從 from 走到 to 的寫法；不能走回傳 null。
export function moveText(board: Chess, from: number[], to: number[], promotion: string): string | null {
  const found = board.moves({ square: squareAt(from), verbose: true }).filter((m) => m.to === squareAt(to));
  return (found.find((m) => m.promotion === promotion) ?? found[0])?.lan ?? null;
}
export const ownPiece = (board: Chess, p: number[]) => board.get(squareAt(p))?.color === board.turn();

export function moveLabel(m: Move): string {
  return `第 ${m.before.split(' ')[5]} 回合，${m.color === 'w' ? '白' : '黑'}方 ${m.san}`;
}

// 棋子為本站自繪，每格 100 單位。
const PIECES: Record<string, string> = {
  p: '<circle cx="50" cy="34" r="14"/><path d="M37 48H63L58 56Q60 70 71 78V87H29V78Q40 70 42 56Z"/>',
  r: '<path d="M27 19H38V28H45V19H55V28H62V19H73V38L64 45V70L73 78V87H27V78L36 70V45L27 38Z"/>',
  n: '<path d="M32 87V80Q35 66 50 54Q41 55 35 62L24 58Q21 50 32 40Q36 26 48 22L50 13L59 22Q77 31 77 58Q77 73 73 87Z"/><circle class="eye" cx="46" cy="36" r="3.5"/>',
  b: '<circle cx="50" cy="17" r="6"/><path d="M50 23Q69 37 65 50Q63 57 57 60L60 72L73 79V87H27V79L40 72L43 60Q37 57 35 50Q31 37 50 23Z"/><path class="line" d="M50 34V48M43 41H57"/>',
  q: '<path d="M21 31L34 52L36 25L46 50L50 19L54 50L64 25L66 52L79 31L70 66L64 72L73 79V87H27V79L36 72L30 66Z"/><circle cx="21" cy="28" r="5"/><circle cx="36" cy="21" r="5"/><circle cx="50" cy="15" r="5"/><circle cx="64" cy="21" r="5"/><circle cx="79" cy="28" r="5"/>',
  k: '<path d="M46 9H54V16H61V24H54V33Q81 30 77 50Q75 60 66 68L64 72L73 79V87H27V79L36 72L34 68Q25 60 23 50Q19 30 46 33V24H39V16H46Z"/>',
};
// 走法用箭頭表示，圓圈裡寫手數或百分比。
export interface Arrow { move: string; text: string; cls: string }
function arrowSvg({ move, text, cls }: Arrow) {
  const [a, b] = [pointOf(move), pointOf(move.slice(2))].map((p) => p.map((v) => v * 100 + 50));
  const len = Math.hypot(b[0] - a[0], b[1] - a[1]), [ux, uy] = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
  const p = (along: number, side = 0) => `${(b[0] - ux * along - uy * side).toFixed(1)} ${(b[1] - uy * along + ux * side).toFixed(1)}`;
  const [mx, my] = [a[0] + (b[0] - a[0]) * 0.5, a[1] + (b[1] - a[1]) * 0.5];
  return `<g class="arrow ${cls}"><path class="shaft" d="M${a[0]} ${a[1]}L${p(36)}"/><path class="head" d="M${p(8)}L${p(42, 24)}L${p(42, -24)}Z"/>${text ? `<circle class="badge" cx="${mx}" cy="${my}" r="25"/><text class="num on-dark" x="${mx}" y="${my}" font-size="${text.length > 2 ? 24 : 34}">${text}</text>` : ''}</g>`;
}
export const sanList = (moves: string[], start: string) => replayChess(moves, start)?.played.map((m) => m.san) ?? [];
export function chessSvg(board: Chess, { last, from, cursor, arrows = [] }: { last?: Move; from?: number[]; cursor?: number[]; arrows?: Arrow[] } = {}) {
  const rect = (cls: string, [x, y]: number[], inset = 0) => `<rect class="${cls}" x="${x * 100 + inset}" y="${y * 100 + inset}" width="${100 - inset * 2}" height="${100 - inset * 2}"/>`;
  let s = '';
  for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) s += rect((x + y) % 2 ? 'dark' : 'light', [x, y]);
  if (last) s += rect('moved', pointOf(last.from)) + rect('moved', pointOf(last.to));
  if (from) s += rect('from', from);
  board.board().forEach((row, y) => row.forEach((p, x) => {
    if (p) s += `<g class="piece ${p.color === 'w' ? 'side-white' : 'side-black'}" transform="translate(${x * 100} ${y * 100})">${PIECES[p.type]}</g>`;
  }));
  if (from) for (const m of board.moves({ square: squareAt(from), verbose: true })) { const [x, y] = pointOf(m.to); s += `<circle class="target" cx="${x * 100 + 50}" cy="${y * 100 + 50}" r="13"/>`; }
  s += arrows.map(arrowSvg).join('');
  if (cursor) s += rect('cursor', cursor, 4);
  return s;
}
