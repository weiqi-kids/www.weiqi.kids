import type { APIRoute } from 'astro';
import { site } from '../data/site.js';
import principles from '../data/principles.json';
export const prerender = false;
// 首頁、十個處境與直播列表是動態頁，不在建置時的 sitemap 裡。
export const GET: APIRoute = () => {
  const body = ['/', '/moves/', '/moves/find/', ...principles.map((p) => `/moves/${p.id}/`), '/live/'].map((p) => `<url><loc>${site.url}${p}</loc></url>`).join('');
  return new Response(`<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${body}</urlset>`, { headers: { 'content-type': 'application/xml; charset=utf-8' } });
};
