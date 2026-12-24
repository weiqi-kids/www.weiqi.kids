"""把標題用字做成兩個小字型檔，並更新 global.css 的 unicode-range：
wenkai-core（介面與主要頁標題，每頁預先載入）、wenkai-more（文章標題、成員姓名與口號，用到才下載）。
用法：python3 scripts/build-font.py <LXGWWenKaiTC-Bold.ttf>（https://github.com/google/fonts/tree/main/ofl/lxgwwenkaitc，OFL）
沒收進來的字由 @fontsource/lxgw-wenkai-tc 的分檔補上，不會缺字。"""
import json, re, subprocess, sys
from pathlib import Path

chars = set(map(chr, range(0x20, 0x7F))) | set('，。、？！：；「」『』（）．→…—％～')
more = set()
def add(t, to=chars): to.update(c for c in t if '\u4e00' <= c <= '\u9fff')
for p in json.loads(Path('src/data/principles.json').read_text()): add(p['situation'] + p['rule'] + p['line'])
for s in json.loads(Path('src/data/move-stories.json').read_text()): add(s['title'])
add(''.join(re.findall(r"label: '([^']*)'", Path('src/data/site.js').read_text())))
for f in Path('src/pages').rglob('*.astro'):
    if any(x in f.parts for x in ('admin', 'account', 'auth', 'oauth')): continue
    add(''.join(re.findall(r'(?:title|text|heading)="([^"]*)"', f.read_text())))
    for m in re.findall(r'<h[12][^>]*>(.*?)</h[12]>|class="display[^>]*>(.*?)<', f.read_text(), re.S): add(''.join(m))
add(Path('src/data/legacy/members.js').read_text(), more)
for d in ('pages', 'news', 'gatherings', 'teachers'):
    for f in Path('src/content', d).rglob('*.md*'): add(''.join(re.findall(r'^title:(.*)$', f.read_text(), re.M)), more)
more -= chars
out = Path('public/fonts'); out.mkdir(exist_ok=True)

def build(name, cs):
    subprocess.run([sys.executable, '-m', 'fontTools.subset', sys.argv[1], '--text=' + ''.join(sorted(cs)), '--flavor=woff2', '--layout-features=vert,vrt2,kern', f'--output-file={out}/{name}.woff2'], check=True)
    runs = []
    for c in sorted(map(ord, cs)):
        if runs and c == runs[-1][1] + 1: runs[-1][1] = c
        else: runs.append([c, c])
    rng = ','.join(f'U+{a:X}' if a == b else f'U+{a:X}-{b:X}' for a, b in runs)
    print(name, len(cs), '字', (out / f'{name}.woff2').stat().st_size // 1024, 'KB')
    return f"@font-face {{ font-family: 'LXGW WenKai TC'; font-weight: 700; font-display: swap; src: url('/fonts/{name}.woff2') format('woff2'); unicode-range: {rng}; }}\n"

face = '/* 標題常用字（scripts/build-font.py 產生） */\n' + build('wenkai-core', chars) + build('wenkai-more', more) + '/* font-end */\n'
css = Path('src/styles/global.css'); t = css.read_text()
t = re.sub(r'/\* 標題常用字.*?/\* font-end \*/\n', '', t, flags=re.S)
css.write_text(t.replace('*, *::before', face + '*, *::before', 1))
