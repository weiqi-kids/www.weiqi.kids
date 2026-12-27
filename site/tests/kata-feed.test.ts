import { expect, test } from 'vitest';
import { daysIn, due, fileName, fitting, missing, packDay, untar } from '../src/lib/kata-feed';
import { lastMonth } from '../src/lib/lichess-feed';
import { readPack, unpackMoves } from '../src/lib/game-search';

function tar(files: Record<string, string>): Uint8Array {
  const out: number[] = [], text = (s: string, n: number) => [...new TextEncoder().encode(s), ...Array(n).fill(0)].slice(0, n);
  for (const [name, body] of Object.entries(files)) {
    const data = [...new TextEncoder().encode(body)];
    out.push(...text(name, 124), ...text(data.length.toString(8).padStart(11, '0'), 32), 48, ...Array(355).fill(0), ...data, ...Array((512 - (data.length % 512)) % 512).fill(0));
  }
  return Uint8Array.from([...out, ...Array(1024).fill(0)]);
}
// 每隔一格下一子，不會提子
const moves = Array.from({ length: 40 }, (_, i) => `;${i % 2 ? 'W' : 'B'}[${String.fromCharCode(97 + (i % 9) * 2)}${String.fromCharCode(97 + Math.floor(i / 9) * 2)}]C[0.5]`).join('');
const sgf = (head: string, body = moves) => `(;FF[4]GM[1]SZ[19]PB[kata1-b18c384nbt-s7436-d3643]PW[乙]HA[0]KM[7]RE[W+R]${head}${body})`;

test('官方目錄：讀出日期，新的在前，不重複', () => {
  const html = ['2026-12-20', '2026-12-22', '2026-12-22', '2026-12-21'].map((d) => `<a href="./${d}rating.tar.bz2">`).join('');
  expect(daysIn(html)).toEqual(['20261222', '20261221', '20261220']);
  expect(fileName('20261222')).toBe('2026-12-22rating.tar.bz2');
  expect(daysIn('<html>維修中</html>')).toEqual([]);
});
test('要補的日期：漏掉的會補，做好的跳過，失敗太多次的先停', () => {
  const done = new Map([['5', { status: 'ready', attempts: 1 }], ['4', { status: 'failed', attempts: 2 }], ['3', { status: 'failed', attempts: 5 }]]);
  expect(missing(['5', '4', '3', '2', '1'], done, 4, 5)).toEqual(['4', '2']);
  expect(missing(['5', '4', '3', '2', '1'], done, 4, Infinity)).toEqual(['4', '3', '2']);
});
test('只收十九路、空盤、不讓子、一般貼目', () => {
  expect(fitting(sgf(''))).toBe(true);
  for (const [a, b] of [['SZ[19]', 'SZ[13]'], ['HA[0]', 'HA[2]'], ['KM[7]', 'KM[-1.5]'], ['RE[W+R]', 'RE[W+R]AB[dd]'], ['RE[W+R]', 'RE[W+R]C[gtype=handicap]']]) expect(fitting(sgf('').replace(a, b)), b).toBe(false);
});
test('打包：略過重複、太短與別的檔案；讀回來是同一盤', () => {
  const r = packDay(tar({ 'd/a.sgf': sgf(''), 'd/same.sgf': sgf('C[gtype=normal]'), 'd/short.sgf': sgf('', ';B[aa]'), 'd/readme.txt': 'x' }), '20261222');
  expect([r.games, r.skipped]).toEqual([1, 2]);
  const p = readPack(r.pack.buffer as ArrayBuffer);
  expect(p.meta[0]).toMatchObject({ b: 'KataGo b18c384nbt', w: '乙', r: 'W+R', e: 'KataGo 評測對局（數子，貼 7）', d: '2026-12-22', n: 40 });
  expect(unpackMoves('go', p.moves)[1]).toEqual([2, 0, 2]);
});
test('下載不完整的檔案會報錯，不會收進半套', () => {
  expect(() => [...untar(tar({ 'a.sgf': 'x'.repeat(2000) }).slice(0, 1500))]).toThrow('不完整');
});

test('一天只在台北 22:00 檢查一次，沒成功才在下個整點再試', () => {
  const ok = [{ status: 'ready', attempts: 1 }], at = (t: string) => Date.parse(t);
  const run = (now: string, checked_at: string | null, days = ok, check_error = '', keep = 1) => due(at(now), { checked_at, check_error }, days, keep, 5);
  const hours = Array.from({ length: 48 }, (_, i) => new Date(at('2026-12-27T00:00:05Z') + i * 3_600_000).toISOString());
  let last = '2026-12-26T14:00:09Z';
  expect(hours.filter((h) => run(h, last) && (last = h))).toEqual(['2026-12-27T14:00:05.000Z', '2026-12-28T14:00:05.000Z']);
  expect(run('2026-12-27T15:00:05Z', '2026-12-26T14:00:09Z')).toBe(true); // 錯過或被 429 擋下
  expect(run('2026-12-27T15:00:05Z', '2026-12-27T14:00:09Z', ok, '讀不到')).toBe(true);
  expect(run('2026-12-27T15:00:05Z', '2026-12-27T14:00:09Z', [{ status: 'failed', attempts: 1 }])).toBe(true);
  expect(run('2026-12-27T15:00:05Z', '2026-12-27T14:00:09Z', [{ status: 'failed', attempts: 5 }])).toBe(false);
  expect(run('2026-12-27T15:00:05Z', '2026-12-27T14:00:09Z', ok, '', 2)).toBe(true);
  expect(run('2026-12-27T15:00:05Z', null)).toBe(true);
});
test('西洋棋等的是上個月，跨年也對', () => {
  expect(lastMonth(new Date('2027-01-05T00:00:00Z'))).toBe('202612');
  expect(lastMonth(new Date('2026-12-31T23:00:00Z'))).toBe('202611');
});
