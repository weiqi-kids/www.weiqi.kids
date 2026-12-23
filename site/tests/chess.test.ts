import { expect, test } from 'vitest';
import { MAX_MOVES, openAt, parseChess, replayChess } from '../src/lib/chess';
import { loadGame } from '../src/lib/board-games';

test('愚人殺：走完是將死，手順能存能讀', () => {
  const m = ['f2f3', 'e7e5', 'g2g4', 'd8h4'];
  expect(replayChess(m)!.board.isCheckmate()).toBe(true);
  expect(parseChess(JSON.stringify(m))).toEqual(m);
});
test('不合規則、格式不對的手順不收', () => {
  for (const bad of ['', '{}', '[1]', '["e2e5"]', '["e7e5"]', '["e2e4","e2e4"]', '["e2e4q"]', '["O-O"]', JSON.stringify(Array(MAX_MOVES + 1).fill('e2e4'))]) expect(parseChess(bad)).toBeNull();
});
test('起始局面：升變要指定變成什麼，壞局面不收', () => {
  const fen = '7k/P7/8/8/8/8/8/K7 w - - 0 1';
  expect(parseChess('["a7a8n"]', fen)).toEqual(['a7a8n']);
  expect(parseChess('["a7a8"]', fen)).toBeNull();
  expect(openAt('亂寫')).toBeNull();
  expect(openAt('8/8/8/8/8/8/8/K7 w - - 0 1')).toBeNull();
  expect(openAt('k7/8/8/8/8/8/8/R6K w - - 0 1')).toBeNull();
});
test('擺棋：先選棋子再選格子，可以王車易位和吃過路兵', async () => {
  const g = await loadGame('chess');
  expect(g.tap([], '', [4, 1], 'q').error).toBeTruthy();
  expect(g.tap([], '', [4, 6], 'q')).toEqual({ from: [4, 6] });
  expect(g.tap([], '', [4, 4], 'q', [4, 6]).moves).toEqual(['e2e4']);
  expect(g.tap([], '', [4, 3], 'q', [4, 6]).moves).toBeUndefined();
  expect(g.tap([], 'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', [6, 7], 'q', [4, 7]).moves).toEqual(['e1g1']);
  expect(g.tap(['e2e4', 'a7a6', 'e4e5', 'd7d5'], '', [3, 2], 'q', [4, 3]).moves!.at(-1)).toBe('e5d6');
  expect(g.label(['e2e4', 'e7e5', 'g1f3'], '')).toBe('第 2 回合，白方 Nf3');
});
