// 匯入棋譜：圍棋 SGF、西洋棋 PGN。只取主線；讀不出來回傳 null。
import { Chess } from 'chess.js';
import { SIZE, legal, type Move } from './go.ts';
export interface Imported { moves: unknown[]; start: string }

export function readSgf(text: string): Imported | null {
  const moves: Move[] = [], size = /(?:^|[^A-Za-z])SZ\[(\d+)\]/.exec(text)?.[1];
  if (!text.trim().startsWith('(') || (size && Number(size) !== SIZE)) return null;
  let i = 0, name = '';
  while (i < text.length) {
    const c = text[i];
    if (c === ')') break; // 第一條走完就是主線
    if (c === '[') {
      let value = '';
      for (i++; i < text.length && text[i] !== ']'; i++) { if (text[i] === '\\') i++; value += text[i] ?? ''; }
      const color = name === 'B' || name === 'AB' ? 1 : name === 'W' || name === 'AW' ? 2 : 0;
      if (color && value && value !== 'tt') { // 空白與 tt 是虛手
        const stones = expand(value);
        if (!stones) return null;
        stones.forEach(([x, y]) => moves.push([x, y, color]));
      }
      i++;
      if (!/^\s*\[/.test(text.slice(i))) name = '';
    } else { if (/[A-Z]/.test(c)) name += c; i++; }
  }
  return moves.length && moves.length <= 500 && legal(moves) ? { moves, start: '' } : null;
}
// "dd" 一點，或讓子常用的 "dd:pp" 整塊。
function expand(v: string): number[][] | null {
  const m = /^([a-s])([a-s])(?::([a-s])([a-s]))?$/.exec(v.trim());
  if (!m) return null;
  const [x, y, x2, y2] = m.slice(1).map((c) => (c ? c.charCodeAt(0) - 97 : -1)), out: number[][] = [];
  for (let a = x; a <= (x2 < 0 ? x : x2); a++) for (let b = y; b <= (y2 < 0 ? y : y2); b++) out.push([a, b]);
  return out;
}

export function readPgn(text: string): Imported | null {
  try {
    const c = new Chess();
    c.loadPgn(text);
    const moves = c.history({ verbose: true }).map((m) => m.lan);
    return moves.length && moves.length <= 300 ? { moves, start: c.getHeaders().FEN ?? '' } : null;
  } catch { return null; }
}
