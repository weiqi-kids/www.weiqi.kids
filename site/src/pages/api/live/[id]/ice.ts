import type { APIRoute } from 'astro';
import { env } from 'cloudflare:workers';
import { liveRoom } from '../../../../server/live';
export const prerender = false;

// 語音連線用的伺服器。設了 TURN 金鑰才有中繼；沒有時，部分手機網路會連不上語音。
export const GET: APIRoute = async ({ params, request }) => {
  const stun = [{ urls: 'stun:stun.cloudflare.com:3478' }];
  const room = await liveRoom(params.id!);
  if (!room || room.status !== 'live' || !room.voice) return Response.json({ error: 'Not found' }, { status: 404 });
  if (!env.TURN_KEY_ID || !env.TURN_KEY_TOKEN) return Response.json({ iceServers: stun });
  // 中繼按流量計費：只給自己網站的頁面，而且限制次數；超過就退回直接連線。
  const ip = request.headers.get('cf-connecting-ip') ?? 'local';
  if (request.headers.get('sec-fetch-site') !== 'same-origin') return Response.json({ iceServers: stun });
  if (env.SEARCH_LIMIT && !(await env.SEARCH_LIMIT.limit({ key: `ice:${ip}` })).success) return Response.json({ iceServers: stun });
  try {
    const r = await fetch(`https://rtc.live.cloudflare.com/v1/turn/keys/${env.TURN_KEY_ID}/credentials/generate-ice-servers`, {
      method: 'POST', headers: { authorization: `Bearer ${env.TURN_KEY_TOKEN}`, 'content-type': 'application/json' }, body: JSON.stringify({ ttl: 14_400 }),
    });
    if (!r.ok) throw new Error(`TURN ${r.status}`);
    return Response.json(await r.json(), { headers: { 'cache-control': 'no-store' } });
  } catch (e) { console.error('turn failed', e); return Response.json({ iceServers: stun }); }
};
