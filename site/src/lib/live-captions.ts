// 即時字幕：說話的人的瀏覽器把聲音轉成文字，直播間只轉送文字；每位觀眾的瀏覽器自己翻成自己的語言。
// 辨識用 SpeechRecognition，翻譯用 Translator（Chrome、Edge）。不支援就顯示原文。
export const SPOKEN: [code: string, name: string][] = [['zh-TW', '國語'], ['en-US', 'English'], ['ja-JP', '日本語'], ['ko-KR', '한국어'], ['zh-CN', '普通话'], ['yue-Hant-HK', '粵語'], ['es-ES', 'Español'], ['fr-FR', 'Français'], ['de-DE', 'Deutsch'], ['vi-VN', 'Tiếng Việt'], ['id-ID', 'Bahasa Indonesia'], ['th-TH', 'ไทย']];
export const READ: [code: string, name: string][] = [['zh-Hant', '繁體中文'], ['en', 'English'], ['ja', '日本語'], ['ko', '한국어'], ['zh', '简体中文'], ['es', 'Español'], ['fr', 'Français'], ['de', 'Deutsch'], ['vi', 'Tiếng Việt'], ['id', 'Bahasa Indonesia'], ['th', 'ไทย']];

// 語系代碼換成翻譯用的代碼：繁體 zh-Hant、簡體 zh，其他只看語言。
export function readCode(tag: string): string {
  const t = tag.toLowerCase();
  if (/^(zh|yue)\b/.test(t)) return /hant|tw|hk|mo/.test(t) ? 'zh-Hant' : 'zh';
  return t.split('-')[0];
}
export const spokenFor = (tag: string) => (SPOKEN.find(([c]) => c.toLowerCase() === tag.toLowerCase()) ?? SPOKEN.find(([c]) => readCode(c) === readCode(tag)) ?? SPOKEN[0])[0];

interface Recognition extends EventTarget {
  lang: string; continuous: boolean; interimResults: boolean; processLocally?: boolean;
  start(track?: MediaStreamTrack): void; stop(): void; abort(): void;
}
type RecognitionClass = { new (): Recognition; available?(o: { langs: string[]; processLocally: boolean }): Promise<string> };
const recognizer = () => { const w = window as unknown as Record<string, RecognitionClass | undefined>; return w.SpeechRecognition ?? w.webkitSpeechRecognition; };
export const canCaption = () => Boolean(recognizer());

// 說話的一方。瀏覽器會自己停（停頓太久、時間到），還在說話就接著開。
export function captioner(onText: (n: number, text: string, final: boolean) => void, onTrouble: (text: string) => void) {
  let rec: Recognition | null = null, n = 0, timer = 0, sent = 0, quick = 0;
  const stop = () => { const r = rec; rec = null; clearTimeout(timer); timer = 0; try { r?.abort(); } catch { /* 已經停了 */ } };
  async function start(lang: string, track: MediaStreamTrack | undefined) {
    stop();
    const Rec = recognizer();
    if (!Rec) return;
    const r = new Rec(); rec = r; quick = 0;
    r.lang = lang; r.continuous = true; r.interimResults = true;
    // 這台電腦已經裝了離線語音，就不把聲音送出去。
    try { if ((await Rec.available?.({ langs: [lang], processLocally: true })) === 'available') r.processLocally = true; } catch { /* 用預設的 */ }
    if (rec !== r) return;
    let began = 0;
    const run = () => { if (rec !== r) return; began = Date.now(); try { r.start(track); } catch { try { r.start(); } catch { stop(); onTrouble('字幕開不起來，語音不受影響。'); } } };
    r.addEventListener('result', (e) => {
      if (rec !== r) return;
      const { results, resultIndex } = e as unknown as { resultIndex: number; results: ArrayLike<ArrayLike<{ transcript: string }> & { isFinal: boolean }> };
      let draft = '';
      for (let i = resultIndex; i < results.length; i++) {
        const text = results[i][0].transcript.trim();
        if (results[i].isFinal) { clearTimeout(timer); timer = 0; if (text) onText(n, text, true); n++; draft = ''; } else draft += text;
      }
      if (!draft) return;
      clearTimeout(timer); // 說到一半的字，最快 0.7 秒送一次
      timer = window.setTimeout(() => { sent = Date.now(); onText(n, draft, false); }, Math.max(0, sent + 700 - Date.now()));
    });
    r.addEventListener('error', (e) => {
      const code = (e as unknown as { error: string }).error;
      if (rec !== r || code === 'no-speech' || code === 'aborted') return;
      stop();
      onTrouble(code === 'language-not-supported' ? '這個瀏覽器聽不懂你選的語言，請換一個。' : '字幕停了，語音不受影響。可以把字幕關掉再打開。');
    });
    r.addEventListener('end', () => {
      if (rec !== r) return;
      quick = Date.now() - began < 1000 ? quick + 1 : 0;
      if (quick > 5) { stop(); return onTrouble('字幕停了，語音不受影響。可以把字幕關掉再打開。'); }
      setTimeout(run, 300);
    });
    run();
  }
  return { start, stop };
}

interface TranslatorLike { translate(text: string): Promise<string> }
type Pair = { sourceLanguage: string; targetLanguage: string };
interface TranslatorClass { availability(p: Pair): Promise<string>; create(p: Pair & { monitor?(m: EventTarget): void }): Promise<TranslatorLike> }
const Translator = () => (window as unknown as { Translator?: TranslatorClass }).Translator;
export const canTranslate = () => Boolean(Translator());

export interface Caption { peer: string; n: number; name: string; text: string; lang: string; final: boolean }
interface Line { cap: Caption; shown: string; lang: string; busy: boolean }

// 看字幕的一方。只留最新兩句；翻譯只追最新的字，不排隊。
export function captionView(box: HTMLElement, getTarget: () => string) {
  const list = box.querySelector('ol')!, get = box.querySelector('button')!;
  const lines = new Map<string, Line>(), tools = new Map<string, Promise<TranslatorLike | null>>();
  let want: Pair | null = null, quiet = 0;

  function draw() {
    const last = [...lines.values()].slice(-2), room = last.reduce((n, l) => n + l.shown.length, 0) <= 44;
    list.replaceChildren(...(room ? last : last.slice(-1)).map((l) => {
      const li = document.createElement('li'), who = document.createElement('strong'), text = document.createElement('span');
      who.textContent = l.cap.name; text.textContent = l.shown; text.lang = l.lang;
      li.appendChild(who); li.appendChild(text);
      return li;
    }));
  }
  const id = (p: Pair) => `${p.sourceLanguage}>${p.targetLanguage}`;
  // 語言包已經在電腦裡就直接用；要下載的話，瀏覽器規定要使用者按一下。
  function tool(p: Pair): Promise<TranslatorLike | null> {
    const had = tools.get(id(p));
    if (had) return had;
    const made = (async () => {
      const T = Translator(), state = T ? await T.availability(p) : 'unavailable';
      if (state === 'available') return T!.create(p);
      if (state !== 'unavailable') { want = p; get.hidden = false; get.disabled = false; get.textContent = '翻譯成我的語言'; }
      return null;
    })().catch(() => null);
    tools.set(id(p), made);
    return made;
  }
  get.addEventListener('click', async () => {
    const p = want;
    if (!p) return;
    get.disabled = true; get.textContent = '準備翻譯…';
    const made = Translator()!.create({ ...p, monitor: (m) => m.addEventListener('downloadprogress', (e) => { get.textContent = `下載語言包 ${Math.round((e as ProgressEvent).loaded * 100)}%`; }) }).catch(() => null);
    const t = await made;
    if (t) { tools.set(id(p), made); want = null; get.hidden = true; lines.forEach((l) => void translate(l)); } else { get.disabled = false; get.textContent = '沒有下載成功，再試一次'; }
  });
  async function translate(l: Line) {
    if (l.busy) return;
    const target = getTarget(), source = readCode(l.cap.lang);
    if (!target || target === source) { l.shown = l.cap.text; l.lang = l.cap.lang; return draw(); }
    l.busy = true;
    const t = await tool({ sourceLanguage: source, targetLanguage: target }), text = l.cap.text;
    const out = t ? await t.translate(text).catch(() => '') : '';
    l.busy = false;
    l.shown = out || text; l.lang = out ? target : l.cap.lang; draw();
    if (out && l.cap.text !== text) void translate(l); // 翻譯期間又多了字
  }
  const clear = () => { clearTimeout(quiet); lines.clear(); box.hidden = true; };
  return {
    clear,
    refresh() { want = null; get.hidden = true; tools.clear(); if (getTarget() === 'off') clear(); else lines.forEach((l) => void translate(l)); },
    add(cap: Caption) {
      if (getTarget() === 'off') return;
      const k = `${cap.peer}:${cap.n}`, old = lines.get(k);
      if (old) old.cap = cap; else lines.set(k, { cap, shown: '…', lang: cap.lang, busy: false });
      while (lines.size > 6) lines.delete(lines.keys().next().value!);
      box.hidden = false; void translate(lines.get(k)!);
      clearTimeout(quiet); quiet = window.setTimeout(clear, 20_000); // 沒人說話就收起來，把位置還給留言
    },
  };
}
