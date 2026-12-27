import { afterEach, expect, test, vi } from 'vitest';
const env: Record<string, string> = vi.hoisted(() => ({}));
vi.mock('cloudflare:workers', () => ({ env }));
import { sendLoginEmail } from '../src/server/mail';

const link = 'https://www.weiqi.kids/auth/magic-link/?token=abc';
afterEach(() => { for (const k of Object.keys(env)) delete env[k]; vi.unstubAllGlobals(); });

test('用 Brevo 寄登入信，頁面上不顯示連結', async () => {
  Object.assign(env, { BREVO_API_KEY: 'k', MAIL_FROM: 'admin@weiqi.kids', MAGIC_LINK_DEBUG: '1' });
  const f = vi.fn(async (_url: string, _init: RequestInit) => new Response('{}', { status: 201 })); vi.stubGlobal('fetch', f);
  expect(await sendLoginEmail('a@example.com', link, 'login')).toEqual({ ok: true });
  const body = JSON.parse(f.mock.calls[0][1].body as string);
  expect(body.to).toEqual([{ email: 'a@example.com' }]);
  expect(body.textContent).toContain(link);
});
test('Brevo 拒絕、連不上或沒設金鑰，都回報失敗', async () => {
  expect(await sendLoginEmail('a@example.com', link, 'login')).toEqual({ ok: false });
  Object.assign(env, { BREVO_API_KEY: 'k', MAIL_FROM: 'admin@weiqi.kids' });
  vi.spyOn(console, 'error').mockImplementation(() => {});
  vi.stubGlobal('fetch', async () => new Response('no', { status: 401 }));
  expect(await sendLoginEmail('a@example.com', link, 'login')).toEqual({ ok: false });
  vi.stubGlobal('fetch', async () => { throw new Error('x'); });
  expect(await sendLoginEmail('a@example.com', link, 'login')).toEqual({ ok: false });
});
