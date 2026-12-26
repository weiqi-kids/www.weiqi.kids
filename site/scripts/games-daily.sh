#!/bin/bash
# 每天由主機的 /etc/cron.d/www-weiqi-kids-games 執行：匯入西洋棋新月份，並補圍棋漏掉的日子。見 docs/agents/game-feed.md。
cd "$(dirname "$0")/.." || exit 1
export CLOUDFLARE_ACCOUNT_ID=9d17db3ab1021898e4873621c147d0ad
echo "== $(date -u +%FT%TZ)"
node scripts/fill-games.mjs --remote --feed lichess
node scripts/fill-games.mjs --remote --feed kata1
