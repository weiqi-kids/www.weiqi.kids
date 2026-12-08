// 表格內只含空白的文字節點一律拿掉。
// 2026-12-08 升版（astro 7.4、@astrojs/markdown-remark 7.3.10、@astrojs/mdx 8.1）後，markdown 表格的 <tr>/<td> 之間改為保留換行；
// 瀏覽器不渲染這些空白，但會讓輸出 HTML 與升版前不同。此外掛讓表格輸出維持升版前的緊湊形式。
const TABLE_PARTS = new Set(['table', 'thead', 'tbody', 'tfoot', 'tr']);

export default function rehypeTableWhitespace() {
  const walk = (node) => {
    if (!node.children) return;
    if (node.type === 'element' && TABLE_PARTS.has(node.tagName)) {
      node.children = node.children.filter((c) => !(c.type === 'text' && /^\s*$/.test(c.value)));
    }
    node.children.forEach(walk);
  };
  return (tree) => walk(tree);
}
