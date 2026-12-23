// 直播的 WebSocket 入口：檢查來源網站、登入身分與禁言，再交給直播間。
import { env } from 'cloudflare:workers';
import type { AstroCookies } from 'astro';
import { loadSession, SESSION_COOKIE } from './session';
import { liveRoom, speaker } from './live';

export async function connectLive(request: Request, id: string): Promise<Response> {
  const url = new URL(request.url);
  if (request.headers.get('upgrade') !== 'websocket') return new Response('需要 WebSocket', { status: 426 });
  if (request.headers.get('origin') !== url.origin) return new Response('Forbidden', { status: 403 });
  const room = await liveRoom(id);
  if (!room || room.status !== 'live') return new Response('Not found', { status: 404 });
  const token = new RegExp(`(?:^|;\\s*)${SESSION_COOKIE}=([^;]+)`).exec(request.headers.get('cookie') ?? '')?.[1];
  const me = token ? (await loadSession({ get: () => ({ value: decodeURIComponent(token) }) } as unknown as AstroCookies))?.account : null;
  const s = me ? await speaker(me.id) : null;
  const muted = me ? Boolean(s?.muted_at) || Boolean(await env.DB.prepare('SELECT 1 FROM live_mutes WHERE room_id = ? AND account_id = ?').bind(id, me.id).first()) : false;
  const headers = new Headers({
    upgrade: 'websocket',
    'x-live-who': encodeURIComponent(JSON.stringify({ id: me?.id ?? null, name: me?.display_name ?? '', admin: me?.is_admin === 1, adult: Boolean(s?.adult_declared_at), muted })),
    'x-live-room': encodeURIComponent(JSON.stringify({ id, host_id: room.host_id, game: room.game, voice: room.voice })),
  });
  return env.LIVE.get(env.LIVE.idFromName(id)).fetch(new Request(url, { headers }));
}
