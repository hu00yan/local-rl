# localrl-recorder（macOS，无录屏）

给 M1 Pro（以及其它 Apple Silicon / Intel Mac）用的 Swift 程序。输出与 Linux / Windows 相同的 JSONL（`source=macos_recorder`, `kind=ui`, `extra.os=macos`）。

| 信号 | 接口 | 权限 |
|---|---|---|
| 键盘（`type_text` / `shortcut` / `key`）、鼠标、滚轮 | `CGEventTap`（**listen-only**，不修改、不拦截） | 输入监控 Input Monitoring |
| 焦点元素、点击目标、窗口切换时的有界 AX 树 | Accessibility API | 辅助功能 Accessibility |
| 前台应用 | `NSWorkspace.didActivateApplicationNotification` | 无 |
| （可选，默认关）低频截图 | `/usr/sbin/screencapture -x` | 屏幕录制 Screen Recording |

## 第一次在自己的 Mac 上编译运行

下面按顺序做一遍即可。如果某一步失败，先看该步下面的说明。

**0. 工具链**
```bash
swift --version
# 若提示 command not found：
xcode-select --install
# 装完再开一个终端
```
不需要完整的 Xcode；Command Line Tools 自带的 Swift 就够。Package.swift 的部署目标是 macOS 13。

**1. 编译**
```bash
cd recorder/macos
swift build -c release
# 产物：.build/release/localrl-recorder
```
若第一次 `swift build` 报某个 AppKit / ApplicationServices API 签名不对：那是 Linux 上只能做语法检查、没在 Mac 上类型检查的遗留问题，按编译器提示改即可，通常是可选类型或枚举名。可移植核心（`RecorderCore`：按键合并、脱敏、JSONL）已在 Linux 上通过测试。

**2. 授权（只做一次）**
```bash
.build/release/localrl-recorder --check-permissions
# 会弹出系统授权对话框；若没弹，按下面手动加。
```
打开 **系统设置 → 隐私与安全性**：

1. **辅助功能 Accessibility**：点 `+`，加入
   - `<仓库>/recorder/macos/.build/release/localrl-recorder`
   - 以及你用来启动它的终端（终端.app、iTerm、VS Code、Cursor…）
   把开关打开。
2. **输入监控 Input Monitoring**：同样把**二进制本身**和终端加进去并打开。
3. **彻底退出终端（Cmd-Q），再打开**，然后重新运行。输入监控只对之后启动的进程生效；只关窗口是不够的。

若列表里看不到二进制：用 `+` 自己浏览到上面的路径。通过 `python -m local_rl record start` 启动时，权限必须给**这个二进制**，不是只给 python。

**3. 同意并开始录**
```bash
# 在仓库根目录，建议用同一个 venv
python -m local_rl consent init --grant macos_recorder
python -m local_rl record start
# 或：
.build/release/localrl-recorder
# 不要在别人的登录会话里跑：若当前用户不是控制台用户，程序会退出。
```
前台会不断打印状态行，例如：
```
[local-rl recorder] RECORDING  session=rec-…  events=12  file=/Users/你/.local-rl/recordings/rec-….jsonl
```
- 停止：`Ctrl-C`，或另开终端 `python -m local_rl record stop`
- 暂停 / 继续：`python -m local_rl record pause`（内部是 `kill -USR1 <pid>`）
- 查看：`python -m local_rl record status` / `inspect`
- 可选截图：`python -m local_rl record start --screenshots-every 30`（还要在系统设置里打开屏幕录制）

输出在 `~/.local-rl/recordings/`（目录 0700，文件 0600），只留在本机。

## 默认隐私
- `AXSecureTextField`：键入只记 `[REDACTED:secure]` 和字符数，不读 value。
- 1Password、Bitwarden、KeePassXC、钥匙串、Passwords、LastPass、Dashlane、Enpass：不记键入、标题、值，也不截图。
- 系统打开 Secure Event Input 时（例如 sudo 密码），event tap 本来就收不到键。
- 入库时 Python 隐私流水线会再跑一遍。

## 在 Linux 上验证过什么
`swift build` + `swift test`（Swift 6.1.2）：`RecorderCore` 4 个单元测试通过。macOS 胶水代码在 Linux 上被 `#if os(macOS)` 去掉，另做过 `swiftc -parse` 语法检查。**类型检查和真机运行只能在 Mac 上做。**
