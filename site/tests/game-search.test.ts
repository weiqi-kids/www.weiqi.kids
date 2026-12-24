import { expect, test } from 'vitest';
import { around, chessMatcher, goMatcher, goQuery, packChess, packGo, readGoQuery, readPack, scan, shapeOf, unpackMoves, writePack, type Match } from '../src/lib/game-search';
import { legal, parseMoves, replay, key, type Move } from '../src/lib/go';
import { openAt, replayChess } from '../src/lib/chess';

const meta = { b: '甲', w: '乙', r: 'B+R', e: '測試賽', d: '2026-01-01', u: '', s: '' };
const pack = (...games: number[][]) => readPack(writePack(games.map((moves) => ({ meta, moves }))).buffer as ArrayBuffer);
const go = (moves: Move[], shape: Move[], range: Parameters<typeof shapeOf>[1] = 'near') => scan(pack(moves.map(packGo)), goMatcher(shapeOf(shape, range)) as Match, '', 0, 9).hits;

// 可以重現的亂數棋局：用正式規則 replay 當標準答案。
function randomGame(seed: number, n: number): Move[] {
  let s = seed, moves: Move[] = [];
  const rnd = (k: number) => { s = (s * 1103515245 + 12345) & 0x7fffffff; return (s >> 8) % k; };
  while (moves.length < n) { const next = [...moves, [rnd(7), rnd(7), (moves.length % 2 ? 2 : 1)] as Move]; if (parseMoves(JSON.stringify(next))) moves = next; else if (rnd(40) === 0) break; }
  return moves;
}

test('打包後讀回來一樣', () => {
  const g: Move[] = [[0, 0, 1], [18, 18, 2], [3, 15, 1]], p = pack(g.map(packGo), [packChess('e7e8q')]);
  expect(p.meta[0]).toEqual({ ...meta, n: 3 });
  expect(unpackMoves('go', p.moves.subarray(0, 3))).toEqual(g);
  expect(unpackMoves('chess', p.moves.subarray(3))).toEqual(['e7e8q']);
});
test('網址寫法讀回來一樣，亂寫的不收', () => {
  const q = goQuery([['3,3', 1], ['16,2', 2]], [0, 0, 9, 9]);
  expect(readGoQuery(q)).toEqual({ stones: [[3, 3, 1], [16, 2, 2]], range: [0, 0, 9, 9] });
  for (const bad of ['b=zz', 'b=dd&w=dd', 'b=dd&r=9.9.1.1', 'b=dd&r=0.0.19.19', 'b=d']) expect(readGoQuery(new URLSearchParams(bad)), bad).toBeNull();
});
test('轉向、鏡射、黑白對調都找得到，範圍裡多一顆就不算', () => {
  const game: Move[] = [[15, 3, 2], [16, 5, 1], [9, 9, 2]];
  expect(go(game, [[3, 3, 1], [5, 2, 2]])[0]).toMatchObject({ at: 2, area: [14, 0, 18, 6] });
  expect(go([[17, 1, 2], ...game], [[3, 3, 1], [5, 2, 2]])).toHaveLength(0);
  expect(go(game, [[3, 3, 1], [6, 2, 2]])).toHaveLength(0);
});
test('提子後的棋形和正式規則算的一致', () => {
  let captures = 0;
  for (let seed = 1; seed <= 30; seed++) {
    const g = randomGame(seed, 60), boards = replay(g)!, last = boards.at(-1)!;
    if (last.size < g.length) captures++;
    const shape = [...last].map(([k, c]) => [...k.split(',').map(Number), c] as Move);
    const want = boards.findIndex((b) => b.size === last.size && [...last].every(([k, c]) => b.get(k) === c));
    const hit = go(g, shape, 'all')[0];
    expect(hit, `第 ${seed} 局`).toBeDefined();
    expect(hit.at).toBeLessThanOrEqual(want);
    // 找到的那一刻，轉回來後棋子數要相同
    expect(boards[hit.at].size).toBe(last.size);
  }
  expect(captures).toBeGreaterThan(5);
});
test('從最後一手框出範圍，靠邊就延伸到邊', () => {
  expect(around([3, 3])).toEqual([0, 0, 7, 7]);
  expect(around([9, 9])).toEqual([5, 5, 13, 13]);
  expect(key([3, 3])).toBe('3,3');
});
test('西洋棋：易位、吃過路兵、升變後的局面，不同走法到同一局面也找得到', () => {
  const line = ['e2e4', 'a7a6', 'e4e5', 'd7d5', 'e5d6', 'g8f6', 'g1f3', 'g7g6', 'f1e2', 'f8g7', 'e1g1', 'e8g8', 'd6c7', 'b8d7', 'c7d8q'];
  const p = pack(line.map(packChess));
  for (let n = 1; n <= line.length; n++) {
    const fen = replayChess(line.slice(0, n))!.board.fen();
    expect(scan(p, chessMatcher(fen) as Match, '', 0, 9).hits[0], fen).toMatchObject({ at: n });
  }
  const other = replayChess(['g1f3', 'g8f6', 'd2d4'])!.board.fen();
  expect(scan(pack(['d2d4', 'g8f6', 'g1f3'].map(packChess)), chessMatcher(other) as Match, '', 0, 9).hits).toHaveLength(1);
  expect(chessMatcher('亂寫')).toBeNull();
  expect(openAt('')).not.toBeNull();
});
test('用棋手或賽事找，找滿一頁會記得停在哪裡', () => {
  const g = [packGo([3, 3, 1])], p = pack(g, g, g);
  const first = scan(p, null, '甲 測試', 0, 2);
  expect(first.hits.map((h) => h.index)).toEqual([0, 1]);
  expect(first.next).toBe(2);
  expect(scan(p, null, '甲 測試', first.next, 2)).toMatchObject({ next: -1, hits: [{ index: 2 }] });
  expect(scan(p, null, '沒有這個人', 0, 9).hits).toHaveLength(0);
});
test('快速檢查合法手順，結果和 replay 相同（含提劫、自殺）', () => {
  let no = 0;
  for (let seed = 1; seed <= 400; seed++) {
    const g = randomGame(seed % 20 + 1, 30 + (seed % 25));
    for (let y = 0; y < 7; y++) { const m = [...g, [seed % 7, y, (seed % 2) + 1] as Move], ok = replay(m) !== null; if (!ok) no++; expect(legal(m)).toBe(ok); }
  }
  expect(no).toBeGreaterThan(100);
  const ko: Move[] = [[1, 0, 1], [2, 0, 2], [0, 1, 1], [3, 1, 2], [1, 2, 1], [2, 2, 2], [9, 9, 1], [1, 1, 2], [2, 1, 1]];
  expect(legal(ko)).toBe(true);
  expect(legal([...ko, [1, 1, 2]])).toBe(false);
  expect(legal([...ko, [9, 10, 2], [9, 12, 1], [1, 1, 2]])).toBe(true);
});
