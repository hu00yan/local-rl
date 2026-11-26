# 计算机使用：沿用已有动作格式，而不是自造一套

录制器输出的仍然是本仓库的 Event JSONL。GUI 动作通过 `local_rl/cua_compat.py` **投影**到已有格式，方便以后接 OSWorld / OpenCUA 运行时。本阶段不写新的 computer-use agent。

## 采用
- **OpenCUA / AgentNet 的 PyAutoGUI 子集**（[Table 1](https://arxiv.org/html/2508.09123)）：`write` / `press` / `hotkey` / `click` / `doubleClick` / `tripleClick` / `middleClick` / `scroll`。这是目前跨系统最常见的一套函数名，OSWorld 的 `pyautogui` 动作空间可以直接执行（`event_to_pyautogui`）。
- **OSWorld `computer_13` JSON**（[actions.py](https://github.com/xlang-ai/OSWorld/blob/main/desktop_env/actions.py)）：`TYPING` / `PRESS` / `HOTKEY` / `CLICK` / `DOUBLE_CLICK` / `SCROLL`（`event_to_osworld`）。
- **OSWorld 风格的有界无障碍树**作为观察：节点字段是 `role` / `title` / `value` / `frame[x,y,w,h]` / `children`，可以展平为 OSWorld a11y 表（tag, name, text, position, size）。Linux=AT-SPI，macOS=AX，Windows=UIA。
- **代码模式**已经在现有 `CodingEnv` 里：`bash` / `write_file` / `read_file` / `submit`。这与 OSWorld 的 `pyautogui`（执行一段 Python）以及 HybridCUA「bash 里既可以跑 shell 也可以跑 pyautogui / 业务代码」是同一类接口。以后接运行时，GUI 轨迹走 CUA 投影，文件和终端任务继续走现在的沙箱动作。

## 不采用 / 只部分采用
- **OpenCUA 默认用整段屏幕录像 + 截图当主观察**：用户明确要求不能靠录屏才能工作。截图只作为可选低频附件（`--screenshots-every`）。无障碍树和结构化键鼠才是默认观察。
- **OpenCUA / AgentNet 在后台默默录、用 OBS 采视频**：与「可见的开始/停止、不隐藏、要同意」冲突，录音频逻辑我们自己做。
- **再发明一套动作方言**：拒绝。`extra.type` 只用 type_text / key / shortcut / click / scroll 这些能一对一映射到上面两套格式的名字。
- **坐标优先**：记录里会带 x,y 作为回退，但同时带焦点/点击处的控件节点，训练和回放应优先走树，而不是只点像素。

consent、脱敏、只存本地、以及本地持续 RL，现有 CUA 工具都不覆盖，这些仍是本仓库的部分。
