// 建置後把「少了結尾斜線」的網址加進 dist/client/_redirects，明確回 301。
// 原因：Cloudflare 靜態資產的 html_handling: force-trailing-slash 補斜線時回 307（暫時轉址），
// 搜尋引擎會把有／無斜線當成兩個網址分開收錄（site-deploy-check 的 redirect-permanent 規則）。
// 放在 check-links 之後跑：站內連結仍必須寫有斜線的正式網址，不靠這些轉址過關。
import { readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const ROOT = 'dist/client';
const FILE = join(ROOT, '_redirects');
const MARK = '# 補結尾斜線（scripts/slash-redirects.mjs 產生）';
const lines = readFileSync(FILE, 'utf8').split('\n');
const END = '# 補結尾斜線結束';
const cut = lines.indexOf(MARK);
const end = lines.indexOf(END);
const base = (cut === -1 ? lines : [...lines.slice(0, cut), ...lines.slice(end === -1 ? lines.length : end + 1)]).filter((l) => l);
const seen = new Set(base.filter((l) => l && !l.startsWith('#')).map((l) => l.split(' ')[0]));

const added = [];
function walk(dir, url) {
  for (const n of readdirSync(dir).sort()) {
    const p = join(dir, n);
    if (!statSync(p).isDirectory()) continue;
    const u = `${url}/${n}`;
    try { statSync(join(p, 'index.html')); if (!seen.has(u)) added.push(`${u} ${u}/ 301`); } catch { /* 這層沒有頁面 */ }
    walk(p, u);
  }
}
walk(ROOT, '');

const total = base.filter((l) => l && !l.startsWith('#')).length + added.length;
// Cloudflare 靜態轉址上限 2,000 條
if (total > 2000) { console.error(`轉址規則共 ${total} 條，超過 Cloudflare 上限 2,000 條。`); process.exit(1); }
// Cloudflare 從第一條含 * 或 :參數 的規則起，後面每一條都算「動態規則」（上限 100 條），所以固定網址的規則要插在它前面。
const firstDynamic = base.findIndex((l) => l && !l.startsWith('#') && /[*:]/.test(l.split(' ')[0]));
const at = firstDynamic === -1 ? base.length : firstDynamic;
writeFileSync(FILE, `${[...base.slice(0, at), MARK, ...added, END, ...base.slice(at)].join('\n')}\n`);
console.log(`補結尾斜線的 301 規則 ${added.length} 條（_redirects 共 ${total} 條）。`);
