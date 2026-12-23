# 《背包乱斗》AI 摆盘可视化网页工具 (`web_tool`)

基于最新训练的 **v5 模型**（`backpack_v3`：`v5_r5_best.pt` + `spatial_policy_v5_r5.pt` + `affinity_r5_best.pt`，自动兼容回退至 `r3` 权重；1.1.10 规则 · BoardTransformerV5 + SpatialPolicy + CombatAffinityPlacer + Bitmask LNS + CRN Racing）与 `oracle/` 游戏解包资源制作的可视化网页摆盘工具。

## 1. 本地启动

- **Windows（双击或终端执行）**：
  在仓库根目录双击运行 `start_web.bat`（或在终端执行 `.\start_web.bat` / `.\web_tool\start.bat`），服务就绪后会自动打开浏览器访问 `http://127.0.0.1:8765`。
  也可以直接指定参数（例如 `.\start_web.bat --port 8766`）。
- **macOS / Linux**：
  ```bash
  ./web_tool/start.sh
  ```

## 2. 一键开启公网访问（内网穿透 + 访问口令保护）

在仓库根目录执行（建议指定自己的口令，不填会自动生成随机口令）：

```bash
BPB_WEB_PASSWORD=你的口令 ./web_tool/share_public.sh
```

脚本会自动启动本地服务（仅监听 `127.0.0.1`，外网必须通过隧道访问）并建立临时 HTTPS 公网隧道，支持 3 种穿透模式（`TUNNEL_MODE`）：

1. **`TUNNEL_MODE=lhr`（默认）**：通过 SSH 22 端口连接 `localhost.run`，无需安装或额外代理即可生成 `https://<id>.lhr.life` 临时公网地址（若你的代理环境阻断了 Cloudflare 端口，此模式可直接使用）。
2. **`TUNNEL_MODE=cf`**：使用内置 `web_tool/bin/cloudflared`（`--protocol http2`）生成 `https://xxxx.trycloudflare.com`（若当前网络可直连 Cloudflare 边缘节点，静态资源与首屏速度更快）。
   ```bash
   TUNNEL_MODE=cf BPB_WEB_PASSWORD=你的口令 ./web_tool/share_public.sh
   ```
3. **`TUNNEL_MODE=ssh`**：使用你自己的公网云服务器进行 SSH 反向隧道转发（无第三方限速，稳定高速）：
   ```bash
   TUNNEL_MODE=ssh SSH_TARGET=user@你的服务器IP REMOTE_PORT=8765 BPB_WEB_PASSWORD=你的口令 ./web_tool/share_public.sh
   ```
   > 若通过 `http://服务器IP:8765` 直接从公网访问，需确保云服务器 `/etc/ssh/sshd_config` 已开启 `GatewayPorts yes`（修改后 `systemctl reload sshd`）且云安全组/防火墙放行 `8765` 端口；若用 Nginx 反代 `127.0.0.1:8765`（推荐，可配 HTTPS），则无需修改 `GatewayPorts`。

使用完成后按 `Ctrl+C` 即可同时关闭公网隧道与本地服务。

### 可选环境变量 / 参数
- `BPB_WEB_PASSWORD`：开启 HTTP Basic Auth 访问口令（浏览器弹出密码框时，**用户名填任意字符**，密码填此口令即可）。
- `BPB_MAX_BUDGET`：限制公网单次 AI 求解最大时间（秒），`share_public.sh` 默认 `20`（服务端直接启动默认 `28`）。
- `TUNNEL_MODE`：穿透方式，可选 `lhr`（默认）、`cf`、`ssh`。
- `SSH_TARGET` / `REMOTE_PORT`：当 `TUNNEL_MODE=ssh` 时指定目标服务器（例如 `root@1.2.3.4`）与远端监听端口（默认 `8765`）。
- `web_tool/server.py` 支持参数：`--host`、`--port`、`--password`、`--max-budget`、`--max-queue`（默认最多允许 4 个任务同时排队，超出返回 HTTP 429）。

## 3. 功能说明

- **右侧图鉴与搜索**：收录全部 519 件物品与 27 种背包，支持按中文名 / 英文名实时搜索和按类型筛选；点击列表项选中后，可通过 `+` / `-` 按钮（或键盘 `+` / `-`）增减数量。
- **储物箱实时统计**：分别展示当前已选的**背包（Bags）**与**物品（Items）**的种类、数量及占格数，提供 63 格上限及奇偶格数提示；内置 5 套真实对局预设阵容方便快速体验。
- **一键 AI 摆盘**：选择职业、回合与思考时间后点击**生成摆盘**，将当前全部背包与物品传给 `backpack_v3`（兼容 `--method v3` 切换 `backpack_v2`）求解，并以游戏原版贴图（0 间隙 7×9 网格、`PotentialSpace` / `Slot` / `FilledSlot`、按 `origin_px` 与顺时针旋转角度对齐）还原显示，支持悬停/点击查看物品坐标、朝向、跨袋桥接及星位/充能路径联动。

## 4. 方案二：整套全云端部署（Mac 关机也能 24 小时访问）

在仓库根目录执行一键部署脚本即可将网页服务、v5 模型、对局库及 C++ 战斗模拟器打包部署到阿里云 ECS（支持断点续传、自动配置 2G Swap、Linux 编译 `libgdcore.so` 与 `systemd` 守护进程）：

```bash
./web_tool/deploy_cloud.sh
```

常用运维命令（在服务器 `39.96.36.133` 上）：
- 查看运行状态：`systemctl status backpack-ai-web`
- 查看实时日志：`journalctl -u backpack-ai-web -f`
- 修改访问口令/超时：编辑 `/opt/backpack-ai/.env` 后执行 `systemctl restart backpack-ai-web`
