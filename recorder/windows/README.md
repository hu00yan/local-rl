# Windows 操作录制器（无录屏）

这是一份**未在 Windows 上编译或运行过**的直接原生程序（C# / .NET 8, `net8.0-windows`）。作者没有 Windows 机器。第一次在 Windows 上 `dotnet build` 可能要改一两个 API 签名。

## 采集什么
| 信号 | 接口 | 权限 / 提示 |
|---|---|---|
| 键盘、鼠标点击、滚轮 | `WH_KEYBOARD_LL` / `WH_MOUSE_LL`（**一律 CallNextHookEx**，不拦截、不修改输入） | 交互式桌面会话 |
| 焦点控件、点击处元素、有界树 | **UI Automation**（`System.Windows.Automation` / IUIAutomation，不是单用 MSAA） | 系统可能弹出“允许辅助功能 / UI Automation”提示，请允许 |
| 前台进程 | `GetForegroundWindow` + pid | 无 |

默认不截屏。密码框：`IsPassword` 或 ControlType/名称像密码；1Password、Bitwarden、KeePass、LastPass 等进程不记键入/标题/值。

## 编译和运行（在 Windows 上）
```bat
winget install Microsoft.DotNet.SDK.8
cd recorder\windows
dotnet build -c Release
python -m local_rl consent init --grant windows_recorder
python -m local_rl record check
python -m local_rl record start
```
或直接：
```bat
.\bin\Release\net8.0-windows\localrl-recorder.exe --i-consent
```
- 停：Ctrl-C，或另开终端 `python -m local_rl record stop`（写 `~/.local-rl/recorder.cmd`）。
- 暂停：`python -m local_rl record pause`。
- 输出：`%USERPROFILE%\.local-rl\recordings\rec-*.jsonl`（只在本地）。
- 只记录**当前交互会话**；若当前 session 不是控制台会话会拒绝启动。

如果 UI Automation 取不到树：确认不是以 Session 0 服务运行，并同意辅助功能提示。部分 UWP / 提升的窗口需要以同样的完整性级别运行。
