# Interview Notes

极简个人面试与基础积累知识库，配合 Antigravity 全局 Skill `/notes` 使用。

## 本地预览

```bash
cd ~/interview-kb
python3 -m http.server 8080
```

浏览器打开 `http://localhost:8080`（手机在同一 Wi-Fi 下也可通过局域网 IP 访问）。

## 部署到手机随时刷（GitHub Pages）

1. 在 GitHub 新建一个仓库（例如 `interview-kb`）。
2. 在本目录初始化并推送：
   ```bash
   cd ~/interview-kb
   git init && git branch -M main
   git add . && git commit -m "init interview notes"
   git remote add origin <你的仓库地址>
   git push -u origin main
   ```
3. 打开 GitHub 仓库 → **Settings → Pages → Source** 选择 `Deploy from a branch`，Branch 选 `main` / `/ (root)` 保存即可，手机浏览器直接访问生成的链接。
