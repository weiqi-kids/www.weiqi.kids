export interface Player { name: string; rank: string; born: string; region: string; note?: string; died?: number }

/** 台灣現在的日期。看頁面的人在哪個時區都一樣。 */
export function taipeiToday(now: Date = new Date()): { year: number; md: string } {
  const [y, m, d] = new Date(now.getTime() + 8 * 3600_000).toISOString().slice(0, 10).split('-');
  return { year: Number(y), md: `${m}-${d}` };
}

/** 今天的壽星；今天沒有人就給下一個有人生日的日子，過了年底接到明年 1 月。 */
export function birthdaysOn<T extends { md: string }>(list: T[], today: { year: number; md: string }): { md: string; year: number; isToday: boolean; people: T[] } {
  const days = [...new Set(list.map((p) => p.md))].sort();
  const md = days.find((d) => d >= today.md) ?? days[0];
  return { md, year: md < today.md ? today.year + 1 : today.year, isToday: md === today.md, people: list.filter((p) => p.md === md) };
}

export function fmtDay(md: string, year: number): string {
  const [m, d] = md.split('-').map(Number);
  return `${m} 月 ${d} 日（${'日一二三四五六'[new Date(Date.UTC(year, m - 1, d)).getUTCDay()]}）`;
}
