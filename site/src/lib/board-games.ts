// 各棋種給擺棋介面的共同介面；要加新棋種，在這裡補一個。西洋棋規則較大，用到才載入。
import { around, goQuery } from './game-search.ts';
import { SIZE, UNIT, boardSvg, parseMoves, replay, type Move } from './go';

export type GameId = 'go' | 'chess';
export const GAMES: Record<GameId, string> = { go: '圍棋', chess: '西洋棋' };
export const isGame = (v: string): v is GameId => Object.hasOwn(GAMES, v);

interface View { from?: number[]; cursor?: number[] }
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
  // 點了一格：回傳新的手順、選起一顆子，或說明為什麼不行。
  tap(moves: unknown[], start: string, p: number[], pen: string, from?: number[]): { moves?: unknown[]; from?: number[]; error?: string };
}

const go: BoardGame = {
  size: SIZE, view: '0 0 760 760', middle: [9, 9], max: 500,
  parse: (json) => parseMoves(json),
  draw: (moves, _start, view) => boardSvg(replay(moves as Move[])!.at(-1)!, { last: (moves as Move[]).at(-1), cursor: view?.cursor }),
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
      return c.chessSvg(board, { ...view, last: played.at(-1) });
    },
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
