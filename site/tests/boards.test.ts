import influence from '../src/data/influence/lee-alphago-2-move-37.json';
import { expect, test } from 'vitest';
import { readBoards } from '../src/lib/remark-boards.mjs';

test('文字棋盤：列號、註解、省略的橫排', () => {
  const s = readBoards('   A B C D E\n19 . ● . . .  ← 說明\n18 . . ○ . .\n17 . . . . .\n...')!;
  expect(s).toHaveLength(1);
  expect(s[0]).toMatchObject({ head: true, cut: true, notes: [{ row: '19', text: '說明' }] });
  expect(s[0].boards[0].rows[0]).toEqual({ label: '19', cells: ['.', '●', '.', '.', '.'] });
});
test('並排的棋盤和平面分開，標題各自對應', () => {
  const s = readBoards('棋盤：      平面：\n1 . ● . . .    →   1  0 1 0 0 0\n2 . . . . .        2  0 0 0 0 0\n3 . . . . .        3  0 0 0 0 0')!;
  expect(s[0].boards.map((b: { title: string }) => b.title)).toEqual(['棋盤', '平面']);
  expect(s[0].boards[1].rows[0]).toEqual({ label: '1', cells: ['0', '1', '0', '0', '0'] });
  expect(s[0].notes).toEqual([]);
});
test('沒有列號的 0／1 方格，第一格是資料', () => {
  const s = readBoards('原始：            平面：\n. ● . . . .    ->    0 1 0 0 0 0\n. . . . . .          1 0 0 0 0 0\n. . . . . .          0 0 0 0 0 0')!;
  expect(s[0].boards[1].rows.map((r: { label: string; cells: string[] }) => r.label + r.cells.join(''))).toEqual(['010000', '100000', '000000']);
});
test('指令輸出、檔案樹不轉', () => {
  for (const t of ['showboard\n=\n 9 . . . . . 9\n 8 . . . . . 8\n 7 . . . . . 7', 'KataGo/\n├── cpp/\n└── docs/', '1 0 1']) expect(readBoards(t)).toBeNull();
});

test('勢力圖的資料：361 點，第 37 手是黑 P10，棋譜合法', () => {
  expect(influence.moves).toHaveLength(37);
  expect(influence.moves[36]).toBe('B P10');
  expect(influence.played).toHaveLength(361);
  expect(influence.passed).toHaveLength(361);
});
