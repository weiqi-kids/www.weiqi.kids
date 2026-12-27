import { env } from 'cloudflare:workers';

export type SendResult = { ok: true; debugLink?: string } | { ok: false };

// 用 Brevo 寄出登入信（站主 2026-12-27 選定）。
// 沒有設金鑰時：staging（MAGIC_LINK_DEBUG=1）改為在頁面上顯示連結供測試；正式環境回報失敗。
export async function sendLoginEmail(to: string, link: string, purpose: 'login' | 'link'): Promise<SendResult> {
  const subject = purpose === 'login' ? '台灣好棋寶寶協會網站登入連結' : '確認綁定 Email 到你的網站帳號';
  const text = `${purpose === 'login' ? '點下面的連結登入' : '點下面的連結，確認把這個 Email 綁定到你的帳號'}（15 分鐘內有效，只能用一次）：\n\n${link}\n\n如果不是你本人申請，請忽略這封信。\n\n台灣好棋寶寶協會`;
  const html = `<p>${purpose === 'login' ? '點下面的連結登入' : '點下面的連結，確認把這個 Email 綁定到你的帳號'}（15 分鐘內有效，只能用一次）：</p><p><a href="${link}">${link}</a></p><p>如果不是你本人申請，請忽略這封信。</p><p>台灣好棋寶寶協會</p>`;
  if (env.BREVO_API_KEY && env.MAIL_FROM) {
    try {
      const r = await fetch('https://api.brevo.com/v3/smtp/email', {
        method: 'POST',
        headers: { 'api-key': env.BREVO_API_KEY, 'content-type': 'application/json', accept: 'application/json' },
        body: JSON.stringify({ sender: { email: env.MAIL_FROM, name: '台灣好棋寶寶協會' }, to: [{ email: to }], subject, textContent: text, htmlContent: html }),
        signal: AbortSignal.timeout(15_000),
      });
      if (r.ok) return { ok: true };
      console.error('brevo rejected', r.status, (await r.text()).slice(0, 300)); // 不記收件人與連結
    } catch (err) {
      console.error('brevo failed', err);
    }
    return { ok: false };
  }
  if (env.MAGIC_LINK_DEBUG === '1') return { ok: true, debugLink: link };
  return { ok: false };
}
