#!/bin/bash
# 由主機的 /etc/cron.d/www-weiqi-kids-games 執行：匯入西洋棋新月份到正式站。上個月的已經有了就直接結束，不去問官方。
# 圍棋由網站自己更新，不在這裡做。見 docs/agents/game-feed.md。
cd "$(dirname "$0")/.." || exit 1
export CLOUDFLARE_ACCOUNT_ID=9d17db3ab1021898e4873621c147d0ad
echo "== $(date -u +%FT%TZ)"
node scripts/fill-games.mjs --production --feed lichess
