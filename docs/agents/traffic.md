# 流量監控

網站使用三種數據來源監控流量：

## 數據來源

| 來源 | 用途 | 數據位置 |
|------|------|----------|
| **GitHub Traffic API** | 頁面瀏覽、流量來源 | `analytics/` |
| **Plausible Analytics** | 即時訪客、行為分析 | Plausible Dashboard |
| **Google Search Console** | 搜尋關鍵字、排名 | GSC Dashboard |

## GitHub Traffic 數據收集

- 由 GitHub Actions 每日自動執行（`.github/workflows/collect-traffic.yml`）
- 原始數據：`analytics/raw/` （保留 30 天）
- 歷史數據：`analytics/history/daily-views.json`、`daily-clones.json`
- 當前快照：`analytics/current/popular-paths.json`、`referrers.json`

## 流量分析指令

```bash
# 產生流量分析報告
./revamp/tools/analyze-traffic.sh

# 查看熱門頁面
cat analytics/current/popular-paths.json | jq '.'

# 查看流量來源
cat analytics/current/referrers.json | jq '.'

# 查看歷史瀏覽趨勢
cat analytics/history/daily-views.json | jq '.views[-7:]'
```

