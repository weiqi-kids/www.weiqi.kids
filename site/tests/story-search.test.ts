import { expect, test, vi } from 'vitest';
import stories from '../src/data/move-stories.json';
import { searchStories } from '../src/server/story-search';

// 假的向量：每則故事一個維度，查詢只指向 concorde。
const at = (i: number) => stories.map((_, j) => (i === j ? 2 : 0));
const concorde = stories.findIndex((s) => s.id === 'concorde');

test('失敗後可以重試，故事向量只算一次，最貼近的排第一', async () => {
  await expect(searchStories('x', async () => { throw new Error('down'); })).rejects.toThrow('down');
  const embed = vi.fn(async (t: string[]) => (t.length === 1 ? [at(concorde)] : t.map((_, i) => at(Math.floor(i / 2)))));
  const hits = await searchStories('捨不得', embed);
  expect(hits[0]).toEqual({ id: 'concorde', score: 1 });
  expect(hits).toHaveLength(stories.length);
  await searchStories('再一次', embed);
  expect(embed.mock.calls.filter(([t]) => t.length > 1)).toHaveLength(1);
});

test('每則故事都有來源和道理，編號不重複', () => {
  for (const s of stories) expect(s.source.url.startsWith('https://') && s.principle.length > 0).toBe(true);
  expect(new Set(stories.map((s) => s.id)).size).toBe(stories.length);
});
