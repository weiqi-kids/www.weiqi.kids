import { existsSync } from 'node:fs';
import { expect, test } from 'vitest';
import principles from '../src/data/principles.json';
import stories from '../src/data/move-stories.json';

test('十訣齊全，每訣都有插畫和故事', () => {
  expect(new Set(principles.map((p) => p.rule)).size).toBe(10);
  for (const p of principles) {
    expect(existsSync(`public/media/moves/${p.image}.webp`), p.image).toBe(true);
    expect(stories.some((s) => s.rule === p.rule), p.rule).toBe(true);
  }
  for (const s of stories) if (s.rule) expect(principles.some((p) => p.rule === s.rule), s.id).toBe(true);
});
