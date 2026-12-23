import type { APIRoute } from 'astro';
import { env } from 'cloudflare:workers';
import stories from '../../../data/move-stories.json';
import { MIN_SCORE, searchStories } from '../../../server/story-search';
export const prerender = false;

const MAX_LENGTH = 100;

export const GET: APIRoute = async ({ url, request }) => {
  const q = (url.searchParams.get('q') ?? '').trim();
  if (!q) return Response.json({ error: '請先寫關鍵字。' }, { status: 400 });
  if (q.length > MAX_LENGTH) return Response.json({ error: `關鍵字最多 ${MAX_LENGTH} 個字。` }, { status: 400 });
  const ip = request.headers.get('cf-connecting-ip') ?? 'local';
  if (env.SEARCH_LIMIT && !(await env.SEARCH_LIMIT.limit({ key: ip })).success) {
    return Response.json({ error: '搜尋太頻繁，請一分鐘後再試。' }, { status: 429 });
  }
  try {
    const ranked = await searchStories(q, async (text) => {
      const res = (await env.AI.run('@cf/baai/bge-m3', { text })) as { data: number[][] };
      return res.data;
    });
    const hits = ranked.filter((h) => h.score >= MIN_SCORE)
      .map((h) => ({ ...stories.find((s) => s.id === h.id), score: Number(h.score.toFixed(2)) }));
    return Response.json({ hits, best: Number(ranked[0].score.toFixed(2)) });
  } catch (e) {
    console.error('story search failed', e);
    return Response.json({ error: '現在找不到故事，請稍後再試。' }, { status: 502 });
  }
};
