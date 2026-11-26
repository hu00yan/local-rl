# Linux 操作录制器（无录屏）

直接的 Linux 程序：`recorder/linux/record.py`。只写与 macOS / Windows 相同的 JSONL 事件（`source=linux_recorder`, `kind=ui`）。

## 采集什么
| 信号 | 接口 | 需要的权限 |
|---|---|---|
| 键盘（合并为 `type_text` / `shortcut` / `key`）、鼠标点击、滚轮 | **优先** evdev（`/dev/input/event*`，只读、**绝不 EVIOCGRAB**） | 当前用户在 `input` 组 |
| 若没有 evdev | X11 RECORD 扩展（`$DISPLAY`，只听不抓） | 能连上你自己的 X 会话 |
| 焦点窗口（标题、WM_CLASS、pid） | EWMH `_NET_ACTIVE_WINDOW`（python-xlib 或 xprop） | `$DISPLAY` |
| 焦点控件 + 有界无障碍树 | AT-SPI2 | `gir1.2-atspi-2.0`，无障碍总线在跑 |

默认**不截屏、不录像**。

## 安装
```bash
# 输入（二选一即可跑起来）
pip install evdev python-xlib          # evdev 需要编译头：apt install python3-dev
sudo usermod -aG input "$USER"         # 然后重新登录，才能读 /dev/input
# 无障碍树
sudo apt install at-spi2-core gir1.2-atspi-2.0 python3-gi
# 部分桌面要打开工具包无障碍：
#   gsettings set org.gnome.desktop.interface toolkit-accessibility true

python -m local_rl consent init --grant linux_recorder
python -m local_rl record check        # 看 evdev / X11 RECORD / AT-SPI 哪项可用
python -m local_rl record start        # 前台，有状态行；Ctrl-C 停止
# 另一个终端：
python -m local_rl record pause|resume|stop|status
python -m local_rl record inspect      # 看最新一条，并映射到 OpenCUA/pyautogui
```

udev（如果加了 `input` 组仍然读不了设备）：
```
# /etc/udev/rules.d/99-input-localrl.rules
KERNEL=="event*", SUBSYSTEM=="input", MODE="0660", GROUP="input"
```
然后 `sudo udevadm control --reload-rules && sudo udevadm trigger`。

## Wayland 的真实限制
Wayland **没有**可移植的全局键盘/鼠标监听协议。本录制器在纯 Wayland 上：
- 若你在 `input` 组里，仍然可以用 evdev 听本机键盘鼠标（这是会话级设备，不是“黑进别人的 seat”）；
- 窗口和控件来自 AT-SPI（GTK/Qt/Firefox/Chromium 通常可以；某些 Electron / 游戏不行）；
- **没有 evdev 时，无法记录按键和点击**，只会尝试记焦点/树，并在启动时说明这一点。
- 没有实现 wlr-foreign-toplevel / ext-workspace：那些是合成器绑定，覆盖不全，而且仍然给不出键鼠事件。

本程序拒绝以 root 运行（除非 `--allow-root`），避免听遍所有 seat 上其他用户的设备。只记录当前用户的 `$DISPLAY` / 当前能读的 input 设备。

## 隐私
密码框（AT-SPI role/state 含 password/protected）只记 `[REDACTED:secure]` 和字符数。1Password、Bitwarden、KeePassXC、Seahorse、KWallet 等不会记下键入、标题或值。入库时 Python 隐私流水线会再跑一遍。

## 故障排除
- `record check` 会分别探测 evdev、X11 RECORD、AT-SPI。有 `/dev/input` 读权限就走 evdev；否则退到 X11 RECORD。两者都没有就只能尝试记焦点/树，启动时会说明。
- AT-SPI 总线在、但桌面是无头/空会话时，控件树可能是空的。录制器会退回到 X11 窗口标题（`_NET_ACTIVE_WINDOW` / `xprop`），不会因此退出。
- X11 RECORD 必须用**两个** Display 连接：一个给 `record_enable_context`（会阻塞），一个给本地事件和 `record_disable_context`。共用一个连接会在停录时触发 `XError`。
- 暂停 / 继续是 `SIGUSR1` / `SIGUSR2`（CLI 的 `record pause` / `resume` 就是发这两个信号）。`Ctrl-C` 或 `SIGTERM` 停止。
- 不要用 root 跑（除非显式 `--allow-root`），避免听到其他 seat 上的设备。
