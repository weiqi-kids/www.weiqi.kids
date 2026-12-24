import { UNIT } from './go';
import type { Area } from './game-search';
// 圍棋盤上比對範圍的虛線框。
export const areaSvg = ([x0, y0, x1, y1]: Area) => `<rect class="area" x="${(x0 + 0.5) * UNIT}" y="${(y0 + 0.5) * UNIT}" width="${(x1 - x0 + 1) * UNIT}" height="${(y1 - y0 + 1) * UNIT}"/>`;
