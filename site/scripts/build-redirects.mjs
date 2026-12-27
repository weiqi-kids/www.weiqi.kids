// 從 data/legacy-map.json 產生 public/_redirects（ADR 0009）。
// - 舊中文網址：兩種寫法（有／無結尾斜線）都 301 到新網址。
// - 舊英文網址 /en/docs/…：有英文版就轉到英文新網址，沒有才轉到中文（ADR 0016）。
// - 其他舊翻譯語系網址 /{locale}/…：先 301 回中文路徑，再由上面的規則轉到新網址。
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';

const LOCALES = ['zh-cn', 'zh-hk', 'ja', 'ko', 'es', 'pt', 'hi', 'id', 'ar'];
const map = JSON.parse(readFileSync('data/legacy-map.json', 'utf8'));

const lines = ['# 由 scripts/build-redirects.mjs 產生，勿手動修改'];
const seen = new Set();
// 共學營成果還沒公開，先暫時轉到共學營首頁（302），不讓舊網址變 404。成果公開後刪掉對應的一行，就會改用 legacy-map 的 301。
const SOON = new Set(['/camp/r/ai-tools/', '/camp/r/supply-chain/', '/camp/r/research/']);
const add = (from, to) => {
  if (from === to || seen.has(from)) return;
  seen.add(from);
  lines.push(SOON.has(to) ? `${from} /camp/ 302` : `${from} ${to} 301`);
};
for (const e of map) {
  if (e.old === '/') continue;
  add(e.old, e.redirect);
  add(e.old.replace(/\/$/, ''), e.redirect);
}
const english = new Set(readdirSync('src/content/en', { recursive: true }).filter((f) => /\.mdx?$/.test(f)).map((f) => `/en/${f.replace(/\.mdx?$/, '')}/`));
for (const e of map) {
  if (e.old === '/') continue;
  const to = english.has(`/en${e.redirect}`) || e.redirect === '/knowledge/' ? `/en${e.redirect}` : e.redirect === '/association/about/' ? '/en/about/' : e.redirect;
  add(`/en${e.old}`, to);
  add(`/en${e.old.replace(/\/$/, '')}`, to);
}
add('/en', '/en/');
lines.push('/en/docs/* /docs/:splat 301');
for (const l of LOCALES) {
  add(`/${l}`, '/');
  add(`/${l}/`, '/');
  lines.push(`/${l}/* /:splat 301`);
}
// 共學營重建前只在 staging 出現過的網址（ADR 0014）。
for (const [from, to] of [
  ['/camp/topics/', '/camp/'], ['/camp/topics/*', '/camp/'], ['/camp/courses/', '/camp/'], ['/camp/courses/*', '/camp/'],
  ['/camp/about/', '/camp/how-it-works/'], ['/camp/instructors/', '/camp/teach/'], ['/camp/instructor-application/', '/camp/teach/'],
]) add(from, to);
// 舊站給搜尋引擎與 AI 用的檔案
add('/index.html', '/');
add('/en/index.html', '/en/');
add('/sitemap.xml', '/sitemap-index.xml');
add('/en/sitemap.xml', '/sitemap-index.xml');
add('/llms-full.txt', '/llms.txt');
writeFileSync('public/_redirects', `${lines.join('\n')}\n`);

// robots.txt：正式站開放索引，staging 一律擋掉
const production = process.env.SITE_ENV === 'production';
writeFileSync('public/robots.txt', production
  ? `User-agent: *\nAllow: /\nDisallow: /account/\nDisallow: /admin/\nDisallow: /auth/\nDisallow: /api/\n\nSitemap: https://www.weiqi.kids/sitemap-index.xml\nSitemap: https://www.weiqi.kids/sitemap-camp.xml\nSitemap: https://www.weiqi.kids/sitemap-moves.xml\n`
  : `# staging：不開放索引\nUser-agent: *\nDisallow: /\n`);
console.log(production ? 'robots.txt：正式站版本' : 'robots.txt：staging 版本（Disallow: /）');
console.log(`轉址規則 ${lines.length - 1} 條已寫入 public/_redirects。`);
