// Worker 入口：
// - /mcp 由 OAuth 保護，交給好棋寶寶 MCP（ADR 0015）；/oauth/token 等由 OAuth 套件處理。
// - 其他網頁交給 Astro（包含 /oauth/authorize/ 授權頁）。
// - /api/live/<id>/ws 是直播間的 WebSocket（ADR 0017）。
// - 每小時排程推進共學營每一團的狀態（ADR 0014），並更新找對局的棋譜（docs/agents/game-feed.md）。
import { OAuthProvider } from '@cloudflare/workers-oauth-provider';
import { handle } from '@astrojs/cloudflare/handler';
import { runScheduled } from './server/camp/cohorts';
import { updateFeed } from './server/game-feed';
import { oauthOptions } from './server/oauth';
import { connectLive } from './server/live-connect';

export { LiveRoom } from './server/live-room';

let provider: OAuthProvider<Cloudflare.Env> | null = null;

export default {
  fetch(request: Request, env: Cloudflare.Env, ctx: ExecutionContext) {
    const live = /^\/api\/live\/([\w-]{36})\/ws$/.exec(new URL(request.url).pathname);
    if (live) return connectLive(request, live[1]);
    provider ??= new OAuthProvider<Cloudflare.Env>({ ...oauthOptions(env.SITE_ORIGIN), defaultHandler: { fetch: handle } as never });
    return provider.fetch(request, env, ctx);
  },
  async scheduled(_controller: ScheduledController, _env: Cloudflare.Env, ctx: ExecutionContext) {
    ctx.waitUntil(runScheduled());
    ctx.waitUntil(updateFeed().catch((e) => console.error('game feed failed', e)));
  },
};
