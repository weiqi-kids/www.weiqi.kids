# 舊站（Docusaurus）

**2026-12-27 已切換，www.weiqi.kids 由新站（`site/`）服務。** 舊站留在 GitHub Pages 供回退，以下的更新與修正步驟不再影響正式官網，修正內容請改 `site/`。

## 退回舊站

Cloudflare → weiqi.kids → DNS，把 `www`（CNAME `weiqi-kids.github.io`）的 Proxy status 從 Proxied 改成 DNS only。要連網域一起退回，再到 GoDaddy 把 nameserver 改回 `ns1`～`ns5.linode.com`（Linode 的設定保留未刪；2026-12-27 請站主把 Linode 的 `www` 改指向 Cloudflare，讓還在問 Linode 的 DNS 也看到新站，要退回時先改回 CNAME `weiqi-kids.github.io`）。裸網域 `weiqi.kids` 仍靠 GitHub Pages 轉到 `www`，所以 GitHub Pages 不能關。

- 位置：repo 根目錄的 `docs/`、`i18n/`、`src/`、`static/`，部署在 GitHub Pages。
- **推送到 `main` 且動到上述目錄，會直接更新正式官網。** 只改新站或工程文件時，commit 訊息加 `[skip ci]`，推送後用 `gh run list` 確認沒有觸發部署。
- 切換前可以更新內容。新站也需要的內容，記到 `revamp/STATUS.md` 的「舊站更新待同步」。

```bash
pnpm start                                             # 根目錄，本機預覽
GIT_USER=weiqi-kids USE_SSH=true pnpm run deploy       # 部署到正式站
```

## 緊急修正 SOP（舊站，切換正式網域前適用）

> **重要**：涉及人名、職稱、公司名稱等敏感資訊的修正，可能造成名譽損害或法律問題，必須最高優先級處理。

### 執行流程

1. **修改檔案後立即部署**
   - 不能只 push 到 main 分支
   - 必須同時部署到 GitHub Pages

2. **標準部署指令**
   ```bash
   GIT_USER=weiqi-kids pnpm run deploy
   ```

3. **部署失敗時的快速替代方案**
   - 如果標準部署失敗或網路不穩定，直接推送已編譯的 build 目錄：
   ```bash
   cd build && git init && git remote add origin https://github.com/weiqi-kids/www.weiqi.kids.git && git add -A && git commit -m "Deploy" && git push -f origin HEAD:gh-pages
   ```

4. **部署完成後立即驗證**
   - 開啟線上網站確認內容已更新
   - 如有快取問題，按 Ctrl+Shift+R 強制刷新
   - 確認無誤才能回報完成

### 禁止事項

- ❌ 只 push 到 main 而不部署
- ❌ 部署失敗後反覆重新編譯（浪費時間）
- ❌ 未驗證線上內容就回報完成

