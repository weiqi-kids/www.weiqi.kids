import { expect, test } from 'vitest';
import ladder from '../src/data/ladder.json';
import { key, parseMoves, play, replay, type Board, type Move } from '../src/lib/go';

test('征子逃到底，最後一手提掉 26 顆', () => {
  const start: Board = new Map([...ladder.B.map((p) => [key(p), 1] as const), ...ladder.W.map((p) => [key(p), 2] as const)]);
  const boards = replay(ladder.L.map(([x, y], i) => [x, y, i % 2 ? 2 : 1] as Move), start)!;
  expect(boards.at(-2)!.size - boards.at(-1)!.size + 1).toBe(26);
  expect(boards.at(-1)!.has('5,5')).toBe(false);
});

test('有子的地方和沒有氣的地方不能下', () => {
  const b: Board = new Map([['1,0', 2], ['0,1', 2]]);
  expect(play(b, [1, 0, 1])).toBeNull();
  expect(play(b, [0, 0, 1])).toBeNull();
  expect(play(b, [0, 0, 2])).not.toBeNull();
});

test('劫不能馬上提回來', () => {
  const setup: Move[] = [[1, 0, 1], [2, 0, 2], [0, 1, 1], [3, 1, 2], [1, 2, 1], [2, 2, 2], [2, 1, 1], [1, 1, 2]];
  expect(replay(setup)!.at(-1)!.has('2,1')).toBe(false);
  expect(replay([...setup, [2, 1, 1]])).toBeNull();
  expect(replay([...setup, [10, 10, 1], [11, 10, 2], [2, 1, 1]])).not.toBeNull();
});

test('表單送來的壞資料一律不收', () => {
  for (const bad of ['', '{}', '[[0,0]]', '[[19,0,1]]', '[[0.5,0,1]]', '[[0,0,3]]', '[[0,0,1],[0,0,2]]', '[["0",0,1]]']) expect(parseMoves(bad)).toBeNull();
  expect(parseMoves('[[3,3,1],[15,15,2]]')).toHaveLength(2);
});

test('變化圖：從分叉處編號，被提走的另外列', async () => {
  const { loadGame } = await import('../src/lib/board-games');
  const go = await loadGame('go');
  // 白子在角上被黑棋提掉：黑 B19、白 A19、黑 A18。
  const moves = [[3, 3, 1], [15, 15, 2], [1, 0, 1], [0, 0, 2], [0, 1, 1]];
  expect(go.parse(JSON.stringify(moves), '')).toEqual(moves);
  const svg = go.draw(moves, '', { after: 2 });
  expect([...svg.matchAll(/<text[^>]*>(\d+)</g)].map((m) => m[1])).toEqual(['1', '3']);
  expect(go.note(moves, '', 2)).toBe('已被提走：2');
  const [x, y, w, h] = go.crop({ k: 'line', start: '', moves, after: 2 }).split(' ').map(Number);
  expect([x, y, w === h]).toEqual([19, 19, true]);
});
test('選點：只收合規則的一手，顏色由伺服器決定', async () => {
  const { loadGame } = await import('../src/lib/board-games');
  const go = await loadGame('go'), chess = await loadGame('chess');
  expect(go.next([[3, 3, 1]], '', [15, 3, 1])).toEqual([15, 3, 2]);
  expect(go.next([[3, 3, 1]], '', [3, 3])).toBeNull();
  for (const bad of [null, 'x', [99, 1], [1.5, 2], {}]) expect(go.next([], '', bad)).toBeNull();
  expect(go.name([], '', [3, 3, 1])).toBe('D16');
  expect(chess.next(['e2e4'], '', 'e7e5')).toBe('e7e5');
  expect(chess.next(['e2e4'], '', 'e7e4')).toBeNull();
  expect(chess.name(['e2e4'], '', 'g8f6')).toBe('Nf6');
  expect(chess.note(['e2e4', 'e7e5', 'g1f3'], '', 1)).toBe('1. e5　2. Nf3');
  expect(chess.draw(['e2e4', 'e7e5'], '', { after: 1 })).toContain('>1</text>');
});
