// 瀏覽器端：用關鍵字找故事，結果畫進清單。兩個頁面共用。
interface Hit { title: string; kind: string; text: string; score: number; source: { name: string; url: string } | null }
const el = (tag: string, text: string, cls = '') => { const n = document.createElement(tag); n.textContent = text; n.className = cls; return n; };

export function storyFinder(status: HTMLElement, list: HTMLElement) {
  let latest = 0;
  return async (q: string) => {
    const mine = ++latest;
    list.textContent = '';
    status.textContent = '正在找故事……';
    let message = '現在找不到故事，請稍後再試。', items: Hit[] = [];
    try {
      const data = await (await fetch(`/api/moves/search/?q=${encodeURIComponent(q)}`)).json() as { hits?: Hit[]; error?: string };
      items = data.hits ?? [];
      message = data.error ?? (items.length ? `找到 ${items.length} 則意思相近的故事` : '故事庫裡還沒有夠像的故事。');
    } catch { /* 連不上時用預設訊息 */ }
    if (mine !== latest) return;
    status.textContent = message;
    for (const h of items) {
      const li = document.createElement('li'), note = el('p', h.source ? '來源：' : '親身經歷', 'muted note');
      for (const n of [el('p', h.kind, 'where'), el('h3', h.title), el('p', h.text)]) li.appendChild(n);
      if (h.source) {
        const a = document.createElement('a');
        a.href = h.source.url; a.rel = 'noopener nofollow'; a.textContent = h.source.name;
        note.appendChild(a);
      }
      note.appendChild(document.createTextNode(`　相近程度 ${h.score}`));
      li.appendChild(note);
      list.appendChild(li);
    }
  };
}
