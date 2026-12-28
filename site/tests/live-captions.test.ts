import { expect, test } from 'vitest';
import { READ, SPOKEN, readCode, spokenFor } from '../src/lib/live-captions';

test('字幕：語系代碼換成翻譯代碼', () => {
  expect(['zh-TW', 'zh-HK', 'zh-Hant', 'yue-Hant-HK', 'zh-CN', 'zh', 'en-GB', 'ja'].map(readCode)).toEqual(['zh-Hant', 'zh-Hant', 'zh-Hant', 'zh-Hant', 'zh', 'zh', 'en', 'ja']);
  expect(['zh-TW', 'en-AU', 'zh-HK', 'zz'].map(spokenFor)).toEqual(['zh-TW', 'en-US', 'zh-TW', 'zh-TW']);
  for (const [c] of SPOKEN) expect(READ.map(([r]) => r)).toContain(readCode(c));
});
