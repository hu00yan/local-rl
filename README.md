# local-rl（P0）

本地优先的数据 + 环境框架：把你平时用 coding agent / 终端 / Mac 的操作，在**你同意、脱敏、只存本地**的前提下变成统一格式的 episode；提供一个隔离的沙箱环境，带可验证的奖励；算法和“技能层”都做成插件。P0 的目标就是“先傻乎乎地跑起来”。

> 代码是英文，文档是中文。数据默认存在 `~/.local-rl/`，不会上传。

## 现在能跑的
```bash
uv venv .venv && . .venv/bin/activate && uv pip install pytest
python -m pytest -q                       # 32 passed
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
recorder/macos/        Swift 全操作录制器（CGEventTap + Accessibility + NSWorkspace，可选截图）
docs/compression.md    32GB M1 Pro 上的压缩候选（带来源）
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

## 下一步（P1）
- zsh preexec/precmd hook 记录 cwd + 退出码 + 时长。
- 把人类 / agent 的 episode 转成 (obs, action) 对，接到沙箱任务里做离线预训练。
- 第一个真算法插件：流式 AVG/Stream-AC 训练离散动作头（Gumbel-Softmax），以及批量 GRPO 训 LoRA（放在 Colab 上）。
- 录制器上 Mac 实机编译运行。
