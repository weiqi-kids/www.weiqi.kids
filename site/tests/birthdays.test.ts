import { describe, it, expect } from 'vitest';
import { birthdaysOn, fmtDay, taipeiToday } from '../src/lib/birthdays';
import players from '../src/data/player-birthdays.json';

const list = players.map((p) => ({ ...p, md: p.born.slice(5) }));
const names = (iso: string) => birthdaysOn(list, taipeiToday(new Date(iso)));

describe('棋士生日', () => {
  it('以台灣日期換日', () => {
    expect(taipeiToday(new Date('2026-12-31T15:59:59Z'))).toEqual({ year: 2026, md: '12-31' });
    expect(taipeiToday(new Date('2026-12-31T16:00:00Z'))).toEqual({ year: 2027, md: '01-01' });
  });
  it('當天有人生日就列出當天全部', () => {
    const r = names('2027-01-11T04:00:00Z');
    expect(r.isToday).toBe(true);
    expect(r.people.map((p) => p.name)).toEqual(expect.arrayContaining(['朴廷桓', '申旻埈', '時越']));
  });
  it('沒有人生日就找下一位，跨年接到 1 月', () => {
    expect(names('2027-01-13T04:00:00Z')).toMatchObject({ md: '01-14', year: 2027, isToday: false });
    expect(birthdaysOn([{ md: '01-05' }], { year: 2026, md: '12-31' })).toMatchObject({ md: '01-05', year: 2027, isToday: false });
  });
  it('星期照實際年份算', () => expect(fmtDay('01-11', 2027)).toBe('1 月 11 日（一）'));
  it('名單沒有重複、日期都存在、不收 2009 年以後出生的人', () => {
    expect(new Set(players.map((p) => p.name)).size).toBe(players.length);
    for (const p of players) {
      expect(new Date(`${p.born}T00:00:00Z`).toISOString().slice(0, 10)).toBe(p.born);
      expect(Number(p.born.slice(0, 4))).toBeLessThan(2009);
    }
  });
});
