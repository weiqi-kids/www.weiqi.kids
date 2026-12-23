import type { APIRoute } from 'astro';
import { env } from 'cloudflare:workers';
import { liveRoom } from '../../../../server/live';
export const prerender = false;

// 語音連線用的伺服器。設了 TURN 金鑰才有中繼；沒有時，部分手機網路會連不上語音。
export const GET: APIRoute = async ({ params }) => {
  const stun = [{ urls: 'stun:stun.cloudflare.com:3478' }];
  const room = await liveRoom(params.id!);
  if (!room || room.status !== 'live' || !room.voice) return Response.json({ error: 'Not found' }, { status: 404 });
  if (!env.TURN_KEY_ID || !env.TURN_KEY_TOKEN) return Response.json({ iceServers: stun });
  try {
    const r = await fetch(`https://rtc.live.cloudflare.com/v1/turn/keys/${env.TURN_KEY_ID}/credentials/generate-ice-servers`, {
      method: 'POST', headers: { authorization: `Bearer ${env.TURN_KEY_TOKEN}`, 'content-type': 'application/json' }, body: JSON.stringify({ ttl: 14_400 }),
    });
    if (!r.ok) throw new Error(`TURN ${r.status}`);
    return Response.json(await r.json());
  } catch (e) { console.error('turn failed', e); return Response.json({ iceServers: stun }); }
};
