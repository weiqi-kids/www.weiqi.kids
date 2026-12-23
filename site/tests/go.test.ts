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
