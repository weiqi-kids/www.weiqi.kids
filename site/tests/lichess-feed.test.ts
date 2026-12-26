import { deflateRawSync } from 'node:zlib';
import { expect, test } from 'vitest';
import { fitting, games, monthFile, monthsIn, packMonth, packNo, unzip } from '../src/lib/lichess-feed';
import { readPack, unpackMoves, type Pack } from '../src/lib/game-search';

const moves = '1. e4 { [%clk 1:30:00] } 1... e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 8. c3 O-O 9. h3 Nb8 10. d4 Nbd7 1-0';
const pgn = (white = 'Cannon, David', elo = 2323, variant = 'Standard', body = moves) => `[Event "公開賽"]\n[Date "2026.10.31"]\n[White "${white}"]\n[Black "乙"]\n[Result "1-0"]\n[WhiteElo "${elo}"]\n[BlackElo "2400"]\n[Variant "${variant}"]\n[BroadcastName "Chess Club \\"A\\" Open"]\n[GameURL "https://lichess.org/broadcast/a/b/c"]\n\n${body}\n\n\n`;
function zip(text: string): Uint8Array {
  const data = deflateRawSync(text), head = new Uint8Array(33), v = new DataView(head.buffer);
  v.setUint32(0, 0x04034b50, true); v.setUint16(8, 8, true); v.setUint32(18, data.length, true); v.setUint16(26, 3, true);
  return Uint8Array.from([...head, ...data, 80, 75, 1, 2, 0, 0]);
}
async function* chunks(b: Uint8Array, n: number) { for (let i = 0; i < b.length; i += n) yield b.slice(i, i + n); }

test('官方目錄：讀出月份；一個月的第幾包', () => {
  expect(monthsIn('lichess_db_broadcast_2026-10.pgn.zip lichess_db_broadcast_2026-11.pgn.zst lichess_db_broadcast_2026-11.pgn.zip')).toEqual(['202611', '202610']);
  expect(monthFile('202611')).toBe('lichess_db_broadcast_2026-11.pgn.zip');
  expect(packNo('202611', 3)).toBe(20261103);
});
test('只收標準棋、雙方等級分 2200 以上', () => {
  expect(fitting(pgn())).toBe(true);
  expect(fitting(pgn('甲', 2199))).toBe(false);
  expect(fitting(pgn('甲', 2323, 'Chess960'))).toBe(false);
});
test('邊下載邊解壓：切得很碎也讀得對，名稱有引號也讀得到，重複與太短的不收', async () => {
  const text = [pgn(), pgn(), pgn('丙'), pgn('丁', 2323, 'Standard', '1. e4 e5 1-0')].join(''), out: Pack[] = [];
  for (const size of [7, 100_000]) {
    out.length = 0;
    expect(await packMonth(games(unzip(chunks(zip(text), size))), async (p) => { out.push(readPack(p.buffer as ArrayBuffer)); })).toEqual({ games: 2, skipped: 2 });
    expect(out[0].meta[0]).toMatchObject({ w: 'Cannon, David', b: '乙', e: 'Chess Club "A" Open', d: '2026-10-31', u: 'https://lichess.org/broadcast/a/b/c', n: 20 });
    expect(unpackMoves('chess', out[0].moves).slice(0, 3)).toEqual(['e2e4', 'e7e5', 'g1f3']);
  }
});
test('下載不完整會報錯', async () => {
  const z = zip(pgn().repeat(50));
  await expect(packMonth(games(unzip(chunks(z.slice(0, z.length - 40), 50))), async () => {})).rejects.toThrow();
});
