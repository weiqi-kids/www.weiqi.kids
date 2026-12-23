import stories from '../data/move-stories.json';

export type Embed = (texts: string[]) => Promise<number[][]>;
export interface Hit { id: string; score: number }

// 低於門檻就不顯示，避免硬湊（ADR 0017）。樣本變多後要重新量。
export const MIN_SCORE = 0.5;

const unit = (v: number[]) => {
  const n = Math.hypot(...v) || 1;
  return v.map((x) => x / n);
};
const dot = (a: number[], b: number[]) => a.reduce((t, x, i) => t + x * b[i], 0);

// 故事向量放在記憶體，每個 Worker 實例只算一次。故事超過一百則時改用 Vectorize（模型一次最多收 100 段）。
let cached: Promise<number[][]> | null = null;
function storyVectors(embed: Embed) {
  cached ??= embed(stories.flatMap((s) => [`${s.title}。${s.text}`, s.principle]))
    .then((v) => v.map(unit))
    .catch((e) => { cached = null; throw e; });
  return cached;
}

// extra：會員投稿，向量在核可時就算好了。
export async function searchStories(q: string, embed: Embed, extra: { id: string; vectors: number[][] }[] = []): Promise<Hit[]> {
  const [vectors, [raw]] = await Promise.all([storyVectors(embed), embed([q])]);
  const u = unit(raw);
  const score = (a: number[], b: number[]) => (dot(a, u) + dot(b, u)) / 2;
  return [
    ...stories.map((s, i) => ({ id: s.id, score: score(vectors[i * 2], vectors[i * 2 + 1]) })),
    ...extra.map((s) => ({ id: s.id, score: score(unit(s.vectors[0]), unit(s.vectors[1])) })),
  ]
    .sort((a, b) => b.score - a.score);
}
