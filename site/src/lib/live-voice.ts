// 語音：參加者彼此直接連線（WebRTC），直播間只負責牽線。說話的人主動連每一位在聽的人。
export interface Peer { peer: string; name: string; speak: boolean }
type Send = (m: unknown) => void;
interface Link { pc: RTCPeerConnection; key: string; sid: string; audio: HTMLAudioElement; queue: Promise<unknown> }

export function voiceMesh(send: Send, iceUrl: string, onTrouble: (text: string) => void) {
  const links = new Map<string, Link>();
  let ice: RTCIceServer[] = [], mic: MediaStream | null = null, mode = '', self = '';
  const drop = (id: string) => { const l = links.get(id); if (l) { l.pc.close(); l.audio.srcObject = null; links.delete(id); } };
  const clear = () => [...links.keys()].forEach(drop);

  function open(id: string, key: string, sid: string): Link {
    drop(id);
    const pc = new RTCPeerConnection({ iceServers: ice }), audio = new Audio();
    const link: Link = { pc, key, sid, audio, queue: Promise.resolve() };
    links.set(id, link);
    mic?.getTracks().forEach((t) => pc.addTrack(t, mic!));
    pc.ontrack = (e) => { audio.srcObject = e.streams[0] ?? new MediaStream([e.track]); audio.play().catch(() => onTrouble('瀏覽器擋住了聲音，請再按一次「開始聽」。')); };
    pc.onicecandidate = (e) => { if (e.candidate) send({ t: 'signal', to: id, data: { sid, ice: e.candidate } }); };
    pc.onconnectionstatechange = () => { if (pc.connectionState === 'failed') onTrouble('有人的語音連不上，可能是網路限制。換個網路再試試。'); };
    return link;
  }

  return {
    get mode() { return mode; },
    get track() { return mic?.getAudioTracks()[0]; },
    set self(id: string) { self = id; },
    // 先取得麥克風再告訴直播間，被拒絕就不會占名額。
    async ask(want: '' | 'listen' | 'speak') {
      // 每次加入都重新拿，頁面開很久也不會用到過期的憑證。
      if (want && !mode) ice = ((await (await fetch(iceUrl)).json()) as { iceServers: RTCIceServer[] }).iceServers;
      if (want === 'speak' && !mic) mic = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
      send({ t: 'voice', mode: want });
    },
    set(next: string) {
      mode = next; clear();
      if (mode !== 'speak') { mic?.getTracks().forEach((t) => t.stop()); mic = null; }
    },
    sync(people: Peer[]) {
      if (!mode) return clear();
      const speaking = mode === 'speak', others = people.filter((p) => p.peer !== self);
      for (const id of links.keys()) if (!others.some((p) => p.peer === id)) drop(id);
      for (const p of others) {
        const key = `${speaking}-${p.speak}`;
        if (links.get(p.peer)?.key === key) continue;
        drop(p.peer);
        // 由說話的人發起；兩邊都說話時，編號大的發起，避免同時撥號。
        if (!speaking || (p.speak && self < p.peer)) continue;
        const l = open(p.peer, key, crypto.randomUUID());
        l.queue = l.pc.createOffer().then((o) => l.pc.setLocalDescription(o)).then(() => send({ t: 'signal', to: p.peer, data: { sid: l.sid, key: `${p.speak}-${speaking}`, sdp: l.pc.localDescription } })).catch(() => {});
      }
    },
    signal(from: string, d: { sid: string; key?: string; sdp?: RTCSessionDescriptionInit; ice?: RTCIceCandidateInit }) {
      if (!mode) return;
      const l = d.sdp?.type === 'offer' ? open(from, d.key ?? '', d.sid) : links.get(from);
      if (!l || l.sid !== d.sid) return; // 舊連線留下的訊息
      l.queue = l.queue.then(async () => {
        if (d.ice) return l.pc.addIceCandidate(d.ice);
        await l.pc.setRemoteDescription(d.sdp!);
        if (d.sdp!.type !== 'offer') return;
        await l.pc.setLocalDescription(await l.pc.createAnswer());
        send({ t: 'signal', to: from, data: { sid: l.sid, sdp: l.pc.localDescription } });
      }).catch(() => {});
    },
  };
}
