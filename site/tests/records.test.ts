import { expect, test } from 'vitest';
import { readPgn, readSgf } from '../src/lib/records';
import { parseChess } from '../src/lib/chess';
import { parseMoves } from '../src/lib/go';

test('SGF：讀主線、略過註解裡的括號、虛手與變化圖', () => {
  const r = readSgf('(;GM[1]SZ[19]PB[甲]C[說明 \\] B[aa\\] (括號)];B[pd];W[dp]C[B[qq\\]];B[tt];W[pp](;B[dd])(;B[cc]))')!;
  expect(r.moves).toEqual([[15, 3, 1], [3, 15, 2], [15, 15, 2], [3, 3, 1]]);
  expect(parseMoves(JSON.stringify(r.moves))).not.toBeNull();
});
test('SGF：讓子與整塊擺子', () => {
  expect(readSgf('(;SZ[19]AB[dd][pp];W[pd])')!.moves).toHaveLength(3);
  expect(readSgf('(;SZ[19]AB[aa:cb])')!.moves).toHaveLength(6);
});
test('SGF：九路、不是棋譜、重複落子都不收', () => {
  for (const bad of ['', '你好', '(;SZ[9];B[aa])', '(;B[aa];W[aa])', '(;B[zz])', '(;SZ[19])']) expect(readSgf(bad), bad).toBeNull();
});
test('PGN：讀手順與指定的起始局面', () => {
  expect(readPgn('[Event "x"]\n\n1. e4 e5 {好棋} 2. Nf3 (2. f4) Nc6 *')!.moves).toEqual(['e2e4', 'e7e5', 'g1f3', 'b8c6']);
  const r = readPgn('[SetUp "1"]\n[FEN "7k/P7/8/8/8/8/8/K7 w - - 0 1"]\n\n1. a8=Q+ Kh7 *')!;
  expect(parseChess(JSON.stringify(r.moves), r.start)).toEqual(['a7a8q', 'h8h7']);
  for (const bad of ['', '亂寫', '1. e5 *']) expect(readPgn(bad), bad).toBeNull();
});
