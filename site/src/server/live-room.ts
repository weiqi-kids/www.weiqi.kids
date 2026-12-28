// 一間直播一個 Durable Object：同步棋盤、留言、語音連線的牽線。身分由 worker.ts 驗證後帶進來。
import { DurableObject } from 'cloudflare:workers';
import principles from '../data/principles.json';
import { loadGame, type BoardGame, type Diagram, type GameId, type Share } from '../lib/board-games';

export const LIMITS = { sockets: 300, speakers: 6, voice: 20, text: 200, caption: 300, idleHours: 6 };
interface Who { peer: string; id: string | null; name: string; admin: boolean; host: boolean; adult: boolean; muted: boolean; voice: '' | 'listen' | 'speak'; tokens: number; at: number }
interface State { room: string; host: string; game: GameId; start: string; moves: unknown[]; at: number; open: boolean; voice: boolean; rule: string; rev: number; ended: boolean }
// 請大家選下一手：進行中棋盤鎖住，一個帳號一票，可以改。結束後結果留到棋盤有變動。
interface Poll { open: boolean; ballots: Record<string, string> }

export class LiveRoom extends DurableObject<Cloudflare.Env> {
  private rules: BoardGame | null = null;
  private state: State | undefined;
  private poll: Poll | null = null;
  private flush: ReturnType<typeof setTimeout> | undefined;

  private async load() {
    if (!this.state) {
      const got = await this.ctx.storage.get<State | Poll>(['state', 'poll']);
      this.state ??= got.get('state') as State | undefined;
      this.poll ??= (got.get('poll') as Poll | undefined) ?? null;
    }
    return this.state;
  }
  private async save(s: State) { this.state = s; await this.ctx.storage.put('state', s); }

  async fetch(request: Request): Promise<Response> {
    const who = JSON.parse(decodeURIComponent(request.headers.get('x-live-who')!)) as Pick<Who, 'id' | 'name' | 'admin' | 'adult' | 'muted'>;
    const room = JSON.parse(decodeURIComponent(request.headers.get('x-live-room')!)) as { id: string; host_id: string; game: GameId; voice: number };
    if (!(await this.load())) await this.save({ room: room.id, host: room.host_id, game: room.game, start: '', moves: [], at: 0, open: false, voice: room.voice === 1, rule: '', rev: 0, ended: false });
    if (this.state!.ended) return new Response('ended', { status: 410 });
    if (this.ctx.getWebSockets().length >= LIMITS.sockets) return new Response('full', { status: 503 });
    const [client, server] = Object.values(new WebSocketPair());
    this.ctx.acceptWebSocket(server);
    const me: Who = { ...who, peer: crypto.randomUUID().slice(0, 8), host: who.id === room.host_id, voice: '', tokens: 20, at: Date.now() };
    server.serializeAttachment(me);
    const { results } = await this.env.DB.prepare('SELECT m.id, m.body, m.board, m.account_id AS account, a.display_name AS name FROM live_messages m JOIN accounts a ON a.id = m.account_id WHERE m.room_id = ? AND m.hidden_by IS NULL ORDER BY m.created_at DESC LIMIT 50').bind(room.id).all();
    this.tell(server, { t: 'hello', peer: me.peer, messages: results.reverse() });
    this.tell(server, this.board());
    this.tell(server, this.ask(me));
    this.people();
    await this.ctx.storage.setAlarm(Date.now() + LIMITS.idleHours * 3_600_000);
    return new Response(null, { status: 101, webSocket: client });
  }

  private tell(ws: WebSocket, m: unknown) { try { ws.send(JSON.stringify(m)); } catch { /* 已離線 */ } }
  private all(m: unknown) { for (const ws of this.ctx.getWebSockets()) this.tell(ws, m); }
  private who(ws: WebSocket) { return ws.deserializeAttachment() as Who; }
  private board() { const { start, moves, at, open, rev, voice, rule } = this.state!; return { t: 'board', start, moves, at, open, rev, voice, rule }; }
  // 每個點有幾成的人選，由多到少。
  private shares(): Share[] {
    const n = new Map<string, number>(), all = Object.values(this.poll?.ballots ?? {});
    for (const b of all) n.set(b, (n.get(b) ?? 0) + 1);
    return [...n].sort((a, b) => b[1] - a[1]).map(([pick, c]) => ({ pick: JSON.parse(pick) as unknown, pct: Math.round((c / all.length) * 100) }));
  }
  // 比例只給主持人和已經選了的人；結束後大家都看得到。
  private ask(me: Who, shares = this.shares()) {
    const p = this.poll;
    if (!p) return { t: 'poll', state: '' };
    const own = me.id ? p.ballots[me.id] : undefined;
    return { t: 'poll', state: p.open ? 'open' : 'done', total: Object.keys(p.ballots).length, pick: own ? JSON.parse(own) : null, votes: !p.open || me.host || own ? shares : null };
  }
  private tellPoll() {
    clearTimeout(this.flush); this.flush = undefined;
    const shares = this.shares();
    for (const w of this.ctx.getWebSockets()) this.tell(w, this.ask(this.who(w), shares));
  }
  private async setPoll(p: Poll | null) { this.poll = p; if (p) await this.ctx.storage.put('poll', p); else await this.ctx.storage.delete('poll'); }
  private async post(room: string, who: { id: string; name: string }, body: string, diagram: Diagram | null) {
    const id = crypto.randomUUID();
    await this.env.DB.prepare('INSERT INTO live_messages (id, room_id, account_id, body, board) VALUES (?, ?, ?, ?, ?)').bind(id, room, who.id, body, diagram ? JSON.stringify(diagram) : '').run();
    this.all({ t: 'say', id, body, board: diagram ? JSON.stringify(diagram) : '', account: who.id, name: who.name });
  }
  private people(gone?: WebSocket) {
    const list = this.ctx.getWebSockets().filter((w) => w !== gone).map((w) => this.who(w));
    this.all({ t: 'people', count: list.length, voice: list.filter((w) => w.voice).map((w) => ({ peer: w.peer, name: w.voice === 'speak' ? w.name : '', speak: w.voice === 'speak' })) });
  }

  async webSocketMessage(ws: WebSocket, raw: string | ArrayBuffer) {
    await this.load();
    const rules = (this.rules ??= await loadGame(this.state?.game ?? 'go'));
    const s = this.state, me = this.who(ws); // 載入規則之後才讀，避免中途被別人改掉
    if (!s || s.ended || typeof raw !== 'string' || raw.length > 20_000) return;
    // 每秒補 5 次、最多存 20 次，防止灌爆；牽線訊息較密，另外放寬。
    const now = Date.now();
    let m: Record<string, unknown>;
    try { m = JSON.parse(raw) as Record<string, unknown>; } catch { return; }
    if (!m || typeof m !== 'object') return;
    me.tokens = Math.min(20, me.tokens + ((now - me.at) / 1000) * 5) - (m.t === 'signal' ? 0.1 : 1); me.at = now;
    if (me.tokens < 0) { me.tokens = 0; ws.serializeAttachment(me); return this.tell(ws, { t: 'error', text: '動作太快了，請慢一點。' }); }
    ws.serializeAttachment(me);
    const boss = me.host || me.admin, no = (text: string) => this.tell(ws, { t: 'error', text });

    switch (m.t) {
      case 'board': {
        if (!me.host && !(s.open && me.id && !me.muted)) return no('現在只有直播主可以擺棋。');
        if (this.poll?.open) { this.tell(ws, this.board()); return no('大家正在選點，先按「結束選點」再擺棋。'); }
        if (m.rev !== s.rev) return this.tell(ws, this.board()); // 別人先擺了，以伺服器的為準
        const start = s.game === 'chess' && me.host && typeof m.start === 'string' ? m.start.slice(0, 100) : s.start;
        const moves = rules.parse(JSON.stringify(m.moves ?? null), start), at = Number(m.at);
        if (!moves || !Number.isInteger(at) || at < 0 || at > moves.length) { this.tell(ws, this.board()); return no('這裡不能下。'); }
        await this.save({ ...s, start, moves, at, rev: s.rev + 1 });
        this.all(this.board());
        if (this.poll) { await this.setPoll(null); this.tellPoll(); }
        return;
      }
      case 'ask': { // 開始或結束「請大家選下一手」
        if (!me.host || !me.id) return;
        const now = s.moves.slice(0, s.at);
        if (m.on === true) {
          if (this.poll?.open) return;
          if (now.length >= rules.max) return no('手數已滿，不能再選下一手。');
          await this.setPoll({ open: true, ballots: {} });
          return this.tellPoll();
        }
        if (!this.poll?.open) return;
        const votes = this.shares(), total = Object.keys(this.poll.ballots).length;
        await this.setPoll(total ? { ...this.poll, open: false } : null);
        this.tellPoll();
        if (!total) return this.tell(ws, { t: 'note', text: '這次沒有人選點。' });
        const top = votes.slice(0, 3).map((v) => `${rules.name(now, s.start, v.pick)} ${v.pct}%`).join('、');
        return this.post(s.room, { id: me.id, name: me.name }, `大家選點，${total} 人回答：${top}`, { k: 'poll', start: s.start, moves: now, total, votes: votes.slice(0, 20) });
      }
      case 'vote': {
        if (!this.poll?.open) return no('選點已經結束了。');
        if (me.host) return;
        if (!me.id) return no('登入後才能選點。');
        if (me.muted) return no('你已被禁言。');
        const pick = rules.next(s.moves.slice(0, s.at), s.start, m.pick);
        if (pick === null) return no('這裡不能下。');
        this.poll.ballots[me.id] = JSON.stringify(pick);
        await this.ctx.storage.put('poll', this.poll);
        this.tell(ws, this.ask(me));
        this.flush ??= setTimeout(() => this.tellPoll(), 400); // 很多人同時選，合併成一次通知
        return;
      }
      case 'open':
        if (!me.host) return;
        await this.save({ ...s, open: m.on === true, rev: s.rev + 1 });
        return this.all(this.board());
      case 'rule': // 主持人標出這一手的道理，觀眾看到對應的處境與故事
        if (!me.host || typeof m.id !== 'string' || (m.id && !principles.some((p) => p.id === m.id))) return;
        await this.save({ ...s, rule: m.id, rev: s.rev + 1 });
        return this.all(this.board());
      case 'say': {
        const line = m.line as { start?: unknown; moves?: unknown; after?: unknown } | undefined;
        let body = typeof m.text === 'string' ? m.text.trim().slice(0, LIMITS.text) : '';
        if (!body && !line) return;
        if (!me.id) return no('登入後才能留言。');
        if (!me.adult) return no('要先聲明已滿 18 歲，才能留言。');
        if (me.muted) return no('你已被禁言。');
        let diagram: Diagram | null = null;
        if (line) {
          const start = s.game === 'chess' && typeof line.start === 'string' ? line.start.slice(0, 100) : '';
          const moves = rules.parse(JSON.stringify(line.moves ?? null), start), after = Number(line.after);
          if (!moves || !Number.isInteger(after) || after < 0 || after >= moves.length) return no('這張變化圖讀不出來，請重新擺一次。');
          diagram = { k: 'line', start, moves, after };
          body ||= `變化圖，接下來 ${moves.length - after} 手`;
        }
        return this.post(s.room, { id: me.id, name: me.name }, body, diagram);
      }
      case 'hide': {
        if (typeof m.id !== 'string') return;
        const r = await this.env.DB.prepare('UPDATE live_messages SET hidden_by = ? WHERE id = ? AND room_id = ? AND (? = 1 OR account_id = ?)').bind(me.id, m.id, s.room, boss ? 1 : 0, me.id).run();
        if (r.meta.changes) this.all({ t: 'hidden', id: m.id });
        return;
      }
      case 'mute': {
        if (!boss || typeof m.account !== 'string' || m.account === s.host) return;
        await this.env.DB.prepare('INSERT OR IGNORE INTO live_mutes (room_id, account_id, by_id) VALUES (?, ?, ?)').bind(s.room, m.account, me.id).run();
        for (const w of this.ctx.getWebSockets()) {
          const x = this.who(w);
          if (x.id === m.account) { w.serializeAttachment({ ...x, muted: true, voice: '' }); this.tell(w, { t: 'muted' }); }
        }
        this.people();
        return this.tell(ws, { t: 'note', text: '已在這場直播禁言這個人。' });
      }
      case 'voice': {
        const want = m.mode === 'speak' || m.mode === 'listen' ? m.mode : '';
        const others = this.ctx.getWebSockets().filter((w) => w !== ws).map((w) => this.who(w));
        if (want && !s.voice) return no('這場直播沒有開語音。');
        if (want === 'speak') {
          if (!me.id || !me.adult) return no('登入並聲明已滿 18 歲，才能說話。');
          if (me.muted) return no('你已被禁言。');
          if (others.filter((w) => w.voice === 'speak').length >= LIMITS.speakers) return no(`最多 ${LIMITS.speakers} 個人同時說話。`);
        }
        if (want && others.filter((w) => w.voice).length >= LIMITS.voice) return no(`語音已滿 ${LIMITS.voice} 人，你還是可以看棋和留言。`);
        ws.serializeAttachment({ ...me, voice: want });
        this.tell(ws, { t: 'voice', mode: want });
        return this.people();
      }
      case 'cap': { // 字幕：只轉送正在說話的人的文字，不保存
        if (me.voice !== 'speak' || typeof m.text !== 'string' || typeof m.lang !== 'string' || !/^[A-Za-z-]{2,12}$/.test(m.lang) || !Number.isInteger(m.n)) return;
        const text = m.text.trim().slice(0, LIMITS.caption);
        return text ? this.all({ t: 'cap', peer: me.peer, n: m.n, name: me.name, text, lang: m.lang, final: m.final === true }) : undefined;
      }
      case 'signal': {
        if (!me.voice || typeof m.to !== 'string') return;
        const to = this.ctx.getWebSockets().find((w) => this.who(w).peer === m.to);
        if (to && this.who(to).voice) this.tell(to, { t: 'signal', from: me.peer, data: m.data });
        return;
      }
      case 'end':
        if (boss) await this.finish('ended', me.id);
    }
  }

  async webSocketClose(ws: WebSocket) { if (await this.load()) this.people(ws); }
  async webSocketError(ws: WebSocket) { if (await this.load()) this.people(ws); }
  // 久沒有新的人進來：還有人在就延後，沒人就結束。
  async alarm() {
    const s = await this.load();
    if (!s || s.ended) return;
    if (this.ctx.getWebSockets().length) await this.ctx.storage.setAlarm(Date.now() + 3_600_000);
    else await this.finish('ended', null);
  }

  // 主持人、管理員或閒置過久時結束；棋譜存進資料庫供回看。
  async finish(status: 'ended' | 'removed', by: string | null, room?: string) {
    const s = await this.load(), id = s?.room ?? room;
    if (!id) return;
    await this.env.DB.batch([
      this.env.DB.prepare('UPDATE live_rooms SET status = ?, ended_at = COALESCE(ended_at, ?), moves = ?, start = ? WHERE id = ?').bind(status, new Date().toISOString(), JSON.stringify(s?.moves ?? []), s?.start ?? '', id),
      this.env.DB.prepare('INSERT INTO audit_log (actor_id, action, target) VALUES (?, ?, ?)').bind(by, `live.${status}`, id),
    ]);
    if (s) await this.save({ ...s, ended: true });
    this.all({ t: 'ended' });
    for (const ws of this.ctx.getWebSockets()) ws.close(1000, 'ended');
    await this.ctx.storage.deleteAlarm();
  }
  async hideMessage(id: string) { this.all({ t: 'hidden', id }); }
}
