import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import react from '@astrojs/react';
import sitemap from '@astrojs/sitemap';
import cloudflare from '@astrojs/cloudflare';
import remarkMath from 'remark-math';
import remarkDirective from 'remark-directive';
import rehypeKatex from 'rehype-katex';
import remarkCallouts from './src/lib/remark-callouts.mjs';
import remarkBoards from './src/lib/remark-boards.mjs';
import rehypeTableWhitespace from './src/lib/rehype-table-whitespace.mjs';

const PRIVATE = /\/live\/new\/|\/(oauth|account|auth|admin)\/|\/forum\/|\/enroll\/|\/materials\/|\/want\//;

export default defineConfig({
  site: 'https://www.weiqi.kids',
  trailingSlash: 'always',
  build: { format: 'directory' },
  adapter: cloudflare({ imageService: 'passthrough', prerenderEnvironment: 'node' }),
  integrations: [
    mdx(),
    react(),
    sitemap({ filter: (page) => page.endsWith('/') && !PRIVATE.test(page) }),
  ],
  markdown: {
    remarkPlugins: [remarkMath, remarkDirective, remarkCallouts, remarkBoards],
    rehypePlugins: [rehypeKatex, rehypeTableWhitespace],
    syntaxHighlight: { type: 'shiki', excludeLangs: ['mermaid', 'math'] },
    shikiConfig: { theme: 'github-light' },
  },
});
