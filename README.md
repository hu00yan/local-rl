# local-rl（P0）

本地优先的数据 + 环境框架：把你平时用 coding agent / 终端 / Mac 的操作，在**你同意、脱敏、只存本地**的前提下变成统一格式的 episode；提供一个隔离的沙箱环境，带可验证的奖励；算法和“技能层”都做成插件。P0 的目标就是“先傻乎乎地跑起来”。

> 代码是英文，文档是中文。数据默认存在 `~/.local-rl/`，不会上传。

## 现在能跑的
```bash
uv venv .venv && . .venv/bin/activate && uv pip install pytest
python -m pytest -q
python -m local_rl tasks                  # 5 个玩具任务
python -m local_rl demo --task fix_add    # 脚本策略端到端解一题（成功 → return≈+0.96）
python -m local_rl demo --policy random   # 随机策略（会失败，用来看奖励和截断）
python -m local_rl consent init --grant claude_code codex shell   # 生成/更新同意清单
python -m local_rl discover               # 只列出会读哪些文件，什么都不读
python -m local_rl ingest --dry-run       # 解析 → 分 episode → 隐私流水线，不写盘
python -m local_rl ingest                 # 写入 ~/.local-rl/data/<source>.episodes.jsonl
```

## 结构
```
local_rl/
  schema.py            统一的带版本 Event / Episode / Observation / Action（dataclass + JSONL，向前兼容）
  privacy/             secrets.py 正则 + gitleaks（可选）| anonymize.py 路径/用户名/邮箱/IP 假名化
                       consent.py 同意清单（默认全关）| pipeline.py 同意门 → 排除 → 脱敏 → 假名化 → 截断
  storage.py           只允许本地目录（拒绝 iCloud/Google Drive/Dropbox/URL），文件 0600
  connectors/          claude_code | codex | cursor | gemini | aider | shell_history（解析器都是容错的）
  episodes.py          按 session + 空闲间隔切成 episode，统计工具调用/报错
  env/                 sandbox.py（子进程隔离；有 docker 时可用 DockerSandbox --network none）
                       env.py（gym 风格 reset/step，验证器钩子）| tasks.py（5 个任务）| textio.py（与模型无关的文本协议）
  algos/               插件接口 Policy / Algorithm(observe=流式, update=批量) + 脚本/随机策略 + noop 算法
  adapters/            技能层插件桩：prefix / projector / action-head / LoRA（白盒）；critic / reranker / proposer（黑盒，可配 API 模型）
recorder/macos/        Swift 录制器（CGEventTap + AX + NSWorkspace，可选截图）
  linux/               evdev 或 X11 RECORD + AT-SPI / xprop
  windows/             C#：WH_*_LL + UI Automation（未在 Windows 上跑过）
docs/compression.md    32GB M1 Pro 上的压缩候选
docs/cua_compat.md     与 OpenCUA / OSWorld 动作格式的投影（不自造方言）
docs/gpu_checklist.md  上 Colab GPU 前的检查清单和 L4 预算
docs/tpu_vs_gpu.md     TPU vs GPU 调查和第一次加速器实验的结论
docs/heldout_eval.md   训练组 / 对照组 / 基座在留出任务上的评测
dist-packages/         macOS 录制器的 tar.gz / zip（给 M1 Pro 用，不是 Python 的 dist/）
tests/                 pytest
```

## 数据源和格式把握程度
| 来源 | 路径 | 把握 | 说明 |
|---|---|---|---|
| Claude Code | `~/.claude/projects/*/*.jsonl` | 高 | user/assistant 记录，内容块 text/thinking/tool_use/tool_result |
| Codex CLI | `~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl`、`archived_sessions` | 中高 | 外层 `{timestamp,type,payload}`（session_meta/response_item/event_msg/turn_context/compacted）；也兼容旧的“每行一个 item”格式 |
| Cursor | `~/.cursor/projects/*/agent-transcripts/`；`state.vscdb`（macOS `~/Library/Application Support/Cursor/User/globalStorage/`，Linux `~/.config/Cursor/...`） | 低-中 | 数据库是逆向得到的：只读 `composerData:*` 和 `bubbleId:*`，**永远不读 `cursorAuth/*`**；先拷贝（含 -wal）再只读打开 |
| Gemini CLI | `~/.gemini/tmp/<hash>/chats/session-*.jsonl\|json`、`checkpoint-*.json`、`logs.json` | 中 | 不同版本布局不同，几种都支持 |
| aider | `<repo>/.aider.chat.history.md` | 中 | Markdown：`####` 是用户，`>` 是工具输出，消息本身没有时间戳 |
| zsh/bash | `~/.zsh_history`（EXTENDED_HISTORY `: ts:dur;cmd`）、`~/.bash_history`（HISTTIMEFORMAT `#ts`） | 高 | 没有 cwd 和退出码；按 10 分钟空闲切 episode |

格式没见过的记录会保留成 `meta` 事件（原始 type 放在 extra 里），坏行会跳过，都不会报错。

## 奖励（P0）
验证器（`verify_cmd` 退出码为 0）+1；每步 −0.01（最短时间式的塑形，对应 Vasan 论文里的 minimum-time）；bash 非零退出 −0.05。在 `CodingEnv(verifiers=[...])` 里可以加自定义验证器。沙箱的 rollout 也会写成同一种 Event，所以人类数据和 agent 数据在同一个库里。

## 与模型无关的设计（长期愿景的接口）
- 观测和动作都走 `env/textio.py` 的结构化文本协议，本地 27B、API 模型、脚本、小技能层都能接。
- `adapters/`：白盒（prefix / projector / action head / LoRA）需要本地权重；黑盒（critic / reranker / proposer）只需要文本进、文本出，可以和任何 API 模型协作。`CooperativePolicy` = 外层模型 + 固定技能层。
- 原则（来自 Songe DESIGN.md）：**经验日志才是资产，权重只是缓存**。换基座时，从日志重新生成 LoRA；技能层通过 projector 跨模型复用。

## 隐私
- 同意清单默认全关（沙箱除外）；没有同意的来源不会被解析入库。
- 默认丢弃模型推理（thinking）块，以及涉及 `~/.ssh`、`~/.gnupg`、`~/.aws`、`~/.config/gcloud` 的事件。
- 脱敏覆盖：私钥、AWS、GitHub、OpenAI/Anthropic/xAI、Google、Slack、Stripe、HF、JWT、Bearer、URL 里的凭据，以及高熵的 `password=`/`token=` 赋值；gitleaks 存在时再扫一遍，命中就把 episode 标记为隔离（quarantined）。
- 家目录变成 `~`，用户名、主机名、邮箱、IP 都替换成稳定的哈希假名。

## P1：真正的 LLM 策略 + GRPO（CPU 上已验证）
```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cpu && uv pip install transformers peft accelerate psutil
python scripts/train_grpo.py --preset cpu --dry-run                 # 约 20 秒：日志概率一致性、强制学习一步、checkpoint 往返
python scripts/train_grpo.py --preset cpu --tasks all --iters 24 --eval-every 8   # 真训练（CPU 上要几十分钟）
```
- `local_rl/llm/policy.py`：`LLMPolicy`（transformers + peft LoRA，默认 Qwen2.5-0.5B-Instruct）。在 assistant 回合里预填 `<action>{"type": "`，并在 `</action>` 处停止生成；预填的部分不参与训练。
- `local_rl/algos/rollout.py`：`RolloutWorker`（G 个 episode 同步推进，批量生成）、`RolloutQueue`（给每组 rollout 打上策略版本号，太旧的丢掉）。现在是同步的，以后把 worker 挪进线程、进程或 vLLM 时，学习端不用改。
- `local_rl/algos/grpo.py`：`GRPOTrainer`（注册名 `grpo`），三种优势估计 `dr_grpo | grpo | rloo`，两种损失聚合 `dr_grpo`（常数归一，去掉长度偏差）和 `grpo`，PPO clip，可选对基座的 KL（关掉 adapter 当参考模型），只更新 LoRA。checkpoint 包含 adapter、优化器和全部 RNG 状态，CPU 上能逐位复现。
- 详细结果见 `docs/p1_cpu_results.md`，上 GPU 之前要过的检查见 `docs/gpu_checklist.md`。
- **留出 / 生成任务**（不进入 `--tasks all` 训练集）：`local_rl/env/tasks.py` 里的 `HELDOUT` 和 `generate_tasks(n, seed)`。冻结贪心评测：
  ```bash
  python scripts/eval_policy.py \
      --adapters base= control=runs/cpu-control/ckpt-24/adapter trained=runs/cpu-main/ckpt-24/adapter \
      --sets train,heldout,generated --max-steps 2,8 --out runs/heldout-eval
  ```
  数字写在 `docs/heldout_eval.md`。
- 格式无关的过程奖励（可选，默认关）：`--process-solved 0.4 --process-delta 0.05`，再配合 `--format-reward` 和 `--max-train-s`（例如 5400 秒封顶）。

## 操作录制器（Linux / macOS / Windows）

在**你自己的机器上、先同意、前台可见**地记录键鼠和界面结构，写成统一的 Event JSONL。默认不录屏。三个录制器是三个独立的原生程序，只共用本仓库的事件 schema 和隐私/同意流水线。

```bash
python -m local_rl consent init --grant linux_recorder    # 或 macos_recorder / windows_recorder
python -m local_rl record check     # 看权限和后端（evdev / X11 / AT-SPI 等）
python -m local_rl record start     # 前台，有状态行；Ctrl-C 停止
# 另一个终端：
python -m local_rl record status
python -m local_rl record pause     # 继续：record resume
python -m local_rl record stop
python -m local_rl record inspect   # 打印时间线，并映射到 OpenCUA / pyautogui
```

- **macOS（可在你的 M1 Pro 上编译运行）**：逐步说明见 `recorder/macos/README.md`（第一次：`swift build -c release`，在系统设置里给**二进制本身**开辅助功能和输入监控，然后 Cmd-Q 终端再开）。拷到 Mac 的包在 `dist-packages/localrl-macos-recorder-*.tar.gz`（也有 zip），用 `python scripts/package_macos_recorder.py` 重新打包。
- **Linux（本开发机可测）**：`recorder/linux/README.md`。有 `/dev/input` 用 evdev，否则用 X11 RECORD。Wayland 上没有可移植的全局键鼠协议，没有 evdev 就录不到点击和按键，这一点是诚实写进 README 的。
- **Windows（没有机器可测，源码按能编译来写）**：`recorder/windows/README.md`。`dotnet build -c Release` 后由同一套 CLI 启动。

密码框和密码管理器默认脱敏。事件可通过 `ingest` 再走一遍隐私流水线。GUI 动作如何接到 OSWorld / OpenCUA：见 `docs/cua_compat.md`。

## 路线图
- **P2 数据 → 训练**：zsh preexec/precmd hook（cwd + 退出码 + 时长）；把人类和 agent 的 episode 转成 (obs, action) 对，先做 SFT/离线 RL 预热，再接 GRPO；任务从真实 session 里自动生成（取最终 diff 和测试当验证器）。
- **P2 流式算法**：AVG / Stream-AC 训练离散动作头（Gumbel-Softmax），在 Mac 上每步更新一次。
- **P3 固定的技能层，与任意外层模型协作（用户的核心想法）**：一个小而固定、属于用户的技能层（critic / reranker / proposer，或者一个与模型无关的 skill embedding 加上每个基座一层薄 projector），外层模型可以是本地 27B，也可以是任意 API。换模型时技能层不用重训，只重新拟合 projector 或 LoRA 缓存；类似给 LLM 外挂动作层或视觉层的做法。接口已经在 `adapters/` 里（`CooperativePolicy`）。
- **P4 模型手术（未来阶段）**：
  - 权重编辑：ROME/MEMIT 一类的定位后编辑，把高频的个人事实或工具用法直接写进少数几层，与 LoRA 对比；
  - 循环 / 递归深度层：把某几层做成可以重复执行的 block（looped / recurrent-depth），测试时按难度增加迭代次数，用更少参数换推理深度；
  - 层的拼接与移植：把技能层当作可插拔的层插进不同基座，验证跨模型的可移植性。
  这些都只在 P1–P3 的环境、数据和评测稳定之后做，并且先在 0.5B 的 CPU 小模型上验证。
- 在 Mac 上第一次 `swift build -c release` 并完成辅助功能 / 输入监控授权（见 recorder/macos/README.md）。拷贝包：`dist-packages/localrl-macos-recorder-*.tar.gz`。
- **第一次加速器实验用 L4 GPU，不用 TPU**（理由见 `docs/tpu_vs_gpu.md`）。现有 PyTorch+peft GRPO 在 TPU 上不是低风险路径。2026-11-26 查过 `colab usage`：余额 0.00 compute units，所以当晚没有开任何 GPU/TPU 会话。
