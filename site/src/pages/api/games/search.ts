import type { APIRoute } from 'astro';
import { env } from 'cloudflare:workers';
import { findGames } from '../../../server/games';
export const prerender = false;

export const GET: APIRoute = async ({ url, request, locals }) => {
  const ip = request.headers.get('cf-connecting-ip') ?? 'local';
  if (env.GAME_LIMIT && !(await env.GAME_LIMIT.limit({ key: ip })).success) return Response.json({ error: '找得太頻繁，請一分鐘後再試。' }, { status: 429 });
  try {
    const r = await findGames(url.searchParams, locals.account?.is_admin === 1);
    return Response.json(r, 'error' in r ? { status: 400 } : { headers: { 'cache-control': 'public, max-age=300' } });
  } catch (e) {
    console.error('game search failed', e);
    return Response.json({ error: '現在找不到棋譜，請稍後再試。' }, { status: 502 });
  }
};
