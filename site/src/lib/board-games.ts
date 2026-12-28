// 各棋種給擺棋介面的共同介面；要加新棋種，在這裡補一個。西洋棋規則較大，用到才載入。
import { around, goQuery } from './game-search.ts';
import { SIZE, UNIT, boardSvg, numbered, parseMoves, pointName, replay, type Move } from './go';

export type GameId = 'go' | 'chess';
export const GAMES: Record<GameId, string> = { go: '圍棋', chess: '西洋棋' };
export const isGame = (v: string): v is GameId => Object.hasOwn(GAMES, v);

// 選點：pick 是一手棋，pct 是選它的人占幾成；由多到少排。
export interface Share { pick: unknown; pct: number }
// 留言附的棋盤：變化圖（從第 after 手之後開始編號），或大家選點的結果。
export type Diagram = { k: 'line'; start: string; moves: unknown[]; after: number } | { k: 'poll'; start: string; moves: unknown[]; total: number; votes: Share[] };
interface View { from?: number[]; cursor?: number[]; after?: number; votes?: Share[]; pick?: unknown }
export interface BoardGame {
  size: number;
  view: string;
  middle: number[];
  max: number;
  // 伺服器與瀏覽器都用它驗證手順；不合規則回傳 null。
  parse(json: string, start: string): unknown[] | null;
  draw(moves: unknown[], start: string, view?: View): string;
  label(moves: unknown[], start: string): string;
  cell(fx: number, fy: number): number[];
  // 用這個局面找對局的查詢；還沒有落子回傳 null。
  query(moves: unknown[], start: string): URLSearchParams | null;
  // 在這個局面接著下這一手；不合規則回傳 null。伺服器收選點時用。
  next(moves: unknown[], start: string, pick: unknown): unknown | null;
  name(moves: unknown[], start: string, pick: unknown): string;
  // 變化圖的文字說明：圍棋是被提走的手數，西洋棋是走法。
  note(moves: unknown[], start: string, after: number): string;
  // 聊天室的小圖只留有變化的那一塊，手數才看得清楚。
  crop(d: Diagram): string;
  // 點了一格：回傳新的手順、選起一顆子，或說明為什麼不行。
  tap(moves: unknown[], start: string, p: number[], pen: string, from?: number[]): { moves?: unknown[]; from?: number[]; error?: string };
}

const go: BoardGame = {
  size: SIZE, view: '0 0 760 760', middle: [9, 9], max: 500,
  parse: (json) => parseMoves(json),
  draw(moves, _start, view) {
    const board = replay(moves as Move[])!.at(-1)!;
    return boardSvg(board, {
      last: (moves as Move[]).at(-1), cursor: view?.cursor, pick: view?.pick as Move | undefined,
      numbers: view?.after === undefined ? undefined : numbered(moves as Move[], view.after, board).on,
      votes: view?.votes?.map((v) => ({ at: v.pick as Move, pct: v.pct })),
    });
  },
  next(moves, start, pick) {
    if (!Array.isArray(pick) || pick.length < 2 || !pick.slice(0, 2).every((n) => Number.isInteger(n) && n >= 0 && n < SIZE)) return null;
    return go.tap(moves, start, pick.slice(0, 2), '0').moves?.at(-1) ?? null;
  },
  name: (_moves, _start, pick) => pointName(pick as Move),
  note(moves, _start, after) {
    const { gone } = numbered(moves as Move[], after, replay(moves as Move[])!.at(-1)!);
    return gone.length ? `已被提走：${gone.join('、')}` : '';
  },
  crop(d) {
    const pts = d.k === 'line' ? (d.moves as Move[]).slice(d.after) : d.votes.map((v) => v.pick as Move);
    const lo = [0, 1].map((i) => Math.min(...pts.map((p) => p[i])) - 2), hi = [0, 1].map((i) => Math.max(...pts.map((p) => p[i])) + 2);
    const span = Math.min(SIZE, Math.max(9, hi[0] - lo[0] + 1, hi[1] - lo[1] + 1));
    const from = [0, 1].map((i) => Math.max(0, Math.min(SIZE - span, Math.round((lo[i] + hi[i] - span + 1) / 2))));
    return `${from[0] * UNIT + UNIT / 2} ${from[1] * UNIT + UNIT / 2} ${span * UNIT} ${span * UNIT}`;
  },
  label: (moves) => `第 ${moves.length} 手`,
  cell: (fx, fy) => [fx, fy].map((v) => Math.round((v * 760) / UNIT) - 1),
  query(moves) {
    const last = (moves as Move[]).at(-1);
    return last ? goQuery(replay(moves as Move[])!.at(-1)!, around(last)) : null;
  },
  tap(moves, _start, [x, y], pen) {
    const last = (moves as Move[]).at(-1);
    const next = [...(moves as Move[]), [x, y, Number(pen) || (last ? 3 - last[2] : 1)] as Move];
    return replay(next) ? { moves: next } : { error: '這裡不能下。' };
  },
};

export async function loadGame(id: GameId): Promise<BoardGame> {
  if (id === 'go') return go;
  const c = await import('./chess');
  return {
    size: 8, view: '0 0 800 800', middle: [4, 6], max: c.MAX_MOVES,
    parse: c.parseChess,
    draw(moves, start, view) {
      const { board, played } = c.replayChess(moves as string[], start)!;
      const arrows = [
        ...(view?.after === undefined ? [] : (moves as string[]).slice(view.after).map((move, i) => ({ move, text: String(i + 1), cls: 'line' }))),
        ...(view?.votes ?? []).map((v, i) => ({ move: v.pick as string, text: String(v.pct), cls: i ? 'vote' : 'vote top' })),
        ...(view?.pick && !view.votes ? [{ move: view.pick as string, text: '', cls: 'mine' }] : []),
      ];
      return c.chessSvg(board, { from: view?.from, cursor: view?.cursor, last: played.at(-1), arrows });
    },
    next: (moves, start, pick) => (typeof pick === 'string' && c.parseChess(JSON.stringify([...moves, pick]), start) ? pick : null),
    name: (moves, start, pick) => c.sanList([...moves, pick] as string[], start).at(-1) ?? '',
    note: (moves, start, after) => c.sanList(moves as string[], start).slice(after).map((s, i) => `${i + 1}. ${s}`).join('　'),
    crop: () => '0 0 800 800',
    label: (moves, start) => c.moveLabel(c.replayChess(moves as string[], start)!.played.at(-1)!),
    cell: (fx, fy) => [fx, fy].map((v) => Math.floor(v * 8)),
    query: (moves, start) => (moves.length || start ? new URLSearchParams({ game: 'chess', fen: c.replayChess(moves as string[], start)!.board.fen().split(' ').slice(0, 2).join(' ') }) : null),
    tap(moves, start, p, pen, from) {
      const { board } = c.replayChess(moves as string[], start)!;
      if (from && from[0] === p[0] && from[1] === p[1]) return {};
      if (c.ownPiece(board, p)) return { from: p };
      if (!from) return { error: board.isGameOver() ? '這盤棋已經結束了。' : `輪到${board.turn() === 'w' ? '白' : '黑'}方，請先點要走的棋子。` };
      const move = c.moveText(board, from, p, pen);
      return move ? { moves: [...moves, move] } : { from, error: '這顆棋子不能走到那裡。' };
    },
  };
}

export const findHref = (q: URLSearchParams | null) => `/moves/find/${q ? `?${q}` : ''}`;
