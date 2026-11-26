# localrl-recorder（macOS 全操作录制器，无录屏）

用三类系统接口记录“用户做了什么”，输出与 Python 端相同 schema 的 JSONL（`source=macos_recorder, kind=ui`）：

| 信号 | 接口 | 需要的权限 |
|---|---|---|
| 键盘（合并为 `type_text` / `shortcut` / `key`）、鼠标点击、滚轮 | `CGEventTap`（**listen-only**，不修改、不拦截输入） | 输入监控 Input Monitoring |
| 焦点元素（role/subrole/title/value/frame）、点击目标元素、窗口切换时的 AX 树快照（深度/节点数受限） | Accessibility API（`AXUIElement`、`AXObserver`、`AXUIElementCopyElementAtPosition`） | 辅助功能 Accessibility |
| 前台应用切换 | `NSWorkspace.didActivateApplicationNotification` | 无 |
| （可选，默认关闭）低频截图 | `/usr/sbin/screencapture -x` | 屏幕录制 Screen Recording（仅开启 `--screenshots-every` 时） |

为什么不用录屏也够：点击事件会带上 **点击处的 AX 元素**（例如 `AXButton "Commit"`），键入会带上 **焦点控件**，切窗口有 **AX 树快照**。这本身就是结构化的 observation/action，比像素更适合训练小模型，存储量也小几个数量级。

## 默认隐私行为
- `AXSecureTextField`（任何密码框）：键入只记录 `[REDACTED:secure]` 和字符数，值永远不读。
- 密码管理器 / 钥匙串（1Password、Bitwarden、KeePassXC、钥匙串访问、Passwords、LastPass、Dashlane、Enpass）：不记录键入文本、标题、值，也不截图。
- AX 值截断到 200 字符，并做 token 正则脱敏（GitHub/OpenAI/AWS/Google/JWT）；Python 端入库时还会再跑一遍完整的隐私流水线。
- macOS 开启 Secure Event Input 时（例如终端里的 sudo 密码提示），系统本身就不会把按键给 event tap。
- 需要同意：`~/.local-rl/consent.json` 里设 `sources.macos_recorder=true` 并设置 `granted_at`，或者显式加 `--i-consent`。
- 输出：`~/.local-rl/recordings/rec-<时间>.jsonl`（权限 0600，目录 0700），只在本地。

## 编译和运行（在 Mac 上）
```bash
cd recorder/macos
swift build -c release
.build/release/localrl-recorder --check-permissions   # 会弹系统授权提示
# 系统设置 > 隐私与安全性 > 辅助功能：添加你的终端（或该二进制）
# 系统设置 > 隐私与安全性 > 输入监控：同上，授权后需重启终端
python -m local_rl consent init --grant macos_recorder   # 或者运行时加 --i-consent
.build/release/localrl-recorder                       # Ctrl-C 停止
.build/release/localrl-recorder --screenshots-every 30   # 可选：每 30 秒截一张（需要屏幕录制权限）
```
选项：`--out DIR`、`--ax-depth 6`、`--ax-max-nodes 400`、`--no-text`（只记快捷键和计数，不记键入内容）。

## 在 Linux 上验证到了什么程度
- `swift build` + `swift test`（Swift 6.1.2，Linux）：可移植核心 `RecorderCore` 能编译，4 个单元测试通过（按键合并、密码框不泄漏、应用排除策略、JSONL 编码）。macOS 胶水代码在 Linux 上被 `#if os(macOS)` 排除，单独用 `swiftc -parse` 做了**语法检查**通过。
- **还没在 macOS 上做类型检查和运行** —— AppKit/ApplicationServices 只在 Mac 上有。第一次在 Mac 上 `swift build` 可能要修一些小的 API 签名问题。

## 已知限制 / TODO
- 终端里的命令内容可以由键入流得到，但更可靠的来源是 shell history connector + preexec hook（P1：zsh hook 记录 cwd 和退出码）。
- 浏览器网页内容：Chrome/Safari 暴露了 AX 树（AXWebArea），但网页很大，所以快照有节点数上限；后续可以做 URL 白名单。
- 后续可加：`IsSecureEventInputEnabled()` 状态记录；把 AX 快照改成增量 diff；按应用的采样率。
