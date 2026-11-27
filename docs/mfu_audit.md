# 开训前 MFU 与问题审计（2026-11-27，Asia/Shanghai）

本文件只写测到的数字。没有开任何 Colab / GPU / TPU 会话，也没有新的训练。

**结论先写在前面：**

- 当前训练器在这台 8 vCPU 盒子上，**端到端 MFU 很低，而且很大一部分不是“算子写得差”，而是时间花在生成时的预填充和沙箱上**。
- 学习器（重算 logprob + 反向）本身并不惨：4 线程、gradient checkpointing、动态形状下，相对本机测到的 FP32 GEMM 峰值，MFU 约 **56%**；相对 AVX-512 理论峰值约 **36%**。
- 生成（`model.generate`）看起来也有约 **20% ISA / 31% GEMM** 的 MFU，但这主要是**预填充**（一次完整前向），不是逐 token 解码。解码占比小。
- 上一轮 `cpu-guided-v3` 在高负载下，墙钟拆开是：**生成 56.7%、学习 37.8%、沙箱 5.2%**。换到 L4 / TPU 后，计算部分会按一到两个数量级缩短，**沙箱 5–7 秒/轮会变成新的墙钟瓶颈**，端到端 MFU 会再掉一截。这是上加速器前最该先处理的工程问题之一。
- **Colab 余额 0.00 compute units**（12:33，Asia/Shanghai），无活动会话。现在不能、也不应该去申请 GPU 或 TPU。
- TPU **不是**“完全不能用”。比昨天的判断更乐观的地方：Tunix 已经有单芯 **v5e-1 + Qwen 0.5B/0.6B LoRA GRPO** 的公开配方；TorchTPU 现在正式支持 static KV cache 和 bounded dynamism。但**第一次有积分时仍应先跑 L4**：现有 PyTorch 栈不用改写，8 分钟 dry-run 就能测到真实的 GPU MFU 和沙箱占比。TPU 要嘛先把形状做静、再烧一次 bring-up，要嘛改写到 Tunix。两条都不是“换个 flag”。

## 0. 积分与会话（只读）

```
$ colab usage          # 2026-11-27 12:33 Asia/Shanghai
Current balance: 0.00 compute units
Usage rate: 0.00/hr
Active assignments: 0
$ colab sessions
[colab] No active sessions found on server.
```

没有尝试 `colab new` / `colab run`。余额为 0 时申请会话会消耗或失败，这里不做。

## 1. 硬件峰值（MFU 分母）

### 1.1 这台盒子的 CPU

- 8 vCPU，`Intel(R) Xeon(R) Processor`，family 6 model 207（0xCF，Emerald Rapids 这一档），标称 **2400 MHz**，超管，无 cpufreq。
- 标志位有 AVX-512 和 AMX（`amx_bf16` / `amx_tile` / `amx_int8`）。`prctl(ARCH_REQ_XCOMP_PERM, XTILEDATA)` 返回 **EINVAL**，所以不能假定用户态已经打开 AMX。
- **理论 ISA 峰值（按 2.4 GHz、每核 2 个 512-bit FMA 端口）**：FP32 = 8 × 2.4e9 × 16 × 2 × 2 = **1.229 TFLOPS**。

**实测 GEMM**（`torch.mm`，4096×4096，先预热再跑 ≥2 秒；`runs/mfu-probe/gemm_t4_t8.json` 与探针同款）。这是更诚实的分母：

| 精度 | 线程 | 测到的 TFLOPS | 相对 2.4 GHz ISA（同线程数） |
|---|---|---|---|
| FP32 | 4 | **0.786**（探针里）/ 0.736（随后复测） | 超过 4 核理论 0.614，说明频率或端口数比 2.4 GHz 标称高 |
| FP32 | 8 | **1.456** | 超过 8 核理论 1.229，同上 |
| BF16 | 4 | **3.37–3.40** | 远超 AVX-512 BF16 的粗算（4 核约 1.23），oneDNN 很可能走了 AMX 或更宽的点积 |
| BF16 | 8 | **3.98** | 4→8 几乎不涨，像是端口 / 带宽饱和 |

当前训练器在 CPU 上是 **fp32**，所以跟训练相关的分母是 FP32：4 线程用 0.786 TFLOPS，8 线程用 1.456 TFLOPS。BF16 的 4 TFLOPS 是换精度之后才用得上的余量，今天没有用。

L4 / TPU 峰值来自厂商公开的**稠密**数字（不含 2:4 稀疏；训练也不会开稀疏）：

| 设备 | 精度 | 峰值 | 来源 |
|---|---|---|---|
| 这台 CPU（8 核，测到的 GEMM） | FP32 | 1.46 TFLOPS | 本文件 §1.1 |
| NVIDIA L4 | FP32 | 30.3 TFLOPS | [NVIDIA L4](https://www.nvidia.com/en-us/data-center/l4/) |
| NVIDIA L4 | BF16 稠密 | **121 TFLOPS**（带稀疏是 242） | 同上，“without sparsity, half” |
| TPU v5e-1 | BF16 | **197 TFLOPS**，HBM 16 GB | [Cloud TPU v5e](https://cloud.google.com/tpu/docs/v5e) |
| TPU v6e-1（Trillium） | BF16 | **918 TFLOPS**，HBM 32 GB（可用约 31.25） | [Cloud TPU v6e](https://docs.cloud.google.com/tpu/docs/v6e) |

相对这台 CPU 的 FP32 GEMM（1.46 TFLOPS），L4 BF16 稠密大约是 **83 倍**峰值，v5e-1 大约 **135 倍**，v6e-1 大约 **630 倍**。这只是峰值比，不是我们这套 GRPO 能吃到的速度。

## 2. FLOPs 分子（约定）

- 模型：**Qwen/Qwen2.5-0.5B-Instruct**。`load_model` 之后非 LoRA 参数 **N = 494,032,768**（hidden=896，24 层，词表 151,936，词嵌入与 lm_head 绑定）。以前 summary 里的 502,830,976 是 **base + LoRA r=16（8,798,208，1.75%）**，不能当 N。
- 惯例分子：**passes × N × tokens**（PaLM / Megatron MFU）。全量训练 fwd+bwd 用 6N；只前向用 2N。
- **LoRA 的调整**：冻住的权重不做 dW（少约 2N），但我们每个学习步前面还要再做一次无梯度的 old-logp 前向（多 2N）。所以 **ppo_epochs=1、有 old-logp 时，LoRA 学习器仍是 6N**，与全量相同。LoRA 的 dW（2×N_lora）忽略不计。
- 生成：预填充 2N × prompt_tokens，解码 2N × new_tokens。忽略注意力里 seq² 的那一项：在本环境 seq≈200–512、24 层时，这项大约只占 6N 的 1% 以内。
- 分子默认用**非 padding token**。若开了 `--pad-to`，日志里会同时给 packed 的 MFU，避免把填零算成有效计算。

实现：`local_rl/algos/mfu.py`，训练日志里每轮写出 `mfu_generate` / `mfu_learn` / `mfu_iter_wall` / `tok_s_generate`（`--pad-to`、`--pad-prompt-to` 也可选静态形状）。

## 3. 受控探针（本机，4 线程，未开训）

`taskset -c 0-3`，`OMP_NUM_THREADS=4`，`OMP_WAIT_POLICY=PASSIVE`。脚本 `scripts/probe_mfu.py`，原始结果 `runs/mfu-probe/summary.json`（不入库）。开始时 load average 约 3.0（1 分钟），盒子上还有别的活，但比 v3 训练时的 8–15 轻。探针峰值 RSS **3789 MB**。第一次把“无 checkpoint、pad_to=768、micro-batch 4”的反向一起跑，进程在 15.6 GB 限制上被杀（137）；改成始终开 gradient checkpointing 之后跑通。这与上次审计里“eval 模式下 checkpoint 等于没开、峰值 13.4 GB”一致。

真实任务的 4 条 observation，贪心，`max_new_tokens=48`，批大小 4。

### 3.1 生成

| 设置 | 墙钟 | 新 token | prompt token（非 pad） | token/s | MFU vs 1.229 TFLOPS ISA | MFU vs 0.786 TFLOPS GEMM |
|---|---|---|---|---|---|---|
| KV cache 开（默认） | 5.804 s / 2 次 | 114 | 1298 | **19.64** | **0.196** | **0.306** |
| `model.config.use_cache=False`，但 `generate(use_cache=True)` | 5.895 s / 2 次 | 114 | 1298 | 19.34 | 0.193 | 0.301 |
| 显式 `use_cache=False` | 23.453 s / 1 次 | 72 | 649 | **3.07** | 0.025 | 0.039 |
| `--pad-prompt-to 512`，cache 开 | 11.393 s / 2 次 | 114 | 1298 | 10.01 | 0.100 | 0.156 |

要读清楚的几点：

- 预填充占 2N token 的 **92%**（1298 / (1298+114)）。所以 0.20 的生成 MFU 几乎是一次短前向的效率，**不是**解码效率。
- `--grad-ckpt` 会设 `model.config.use_cache=False`。旧注释写“generate 会显式传 use_cache”，代码里其实没传。实测：只改 config **并不会**关掉 KV cache（19.3 vs 19.6 token/s）。真正关掉会慢 **6.4 倍**（3.07 vs 19.64）。已经在 `generate_batch` 里显式传 `use_cache=True`，避免以后依赖 HF 默认。
- 静态 prompt 填到 512：预填充多做了约 3 倍 pad，速度掉到一半。这是 TPU/XLA 静态形状要付的税。本环境真实 prompt 大约 162 token，填到 256 会便宜得多。

P1 文档里 8 线程、批 4、约 25–30 token/s，和这次 4 线程 19.6 是同一数量级。

### 3.2 学习器（old-logp 前向 + 训练前向 + LoRA 反向，每设置 2 个 epoch）

8 个样本，micro-batch 4，带 gradient checkpointing，训练模式。

| 设置 | 墙钟 | 非 pad seq token | packed | seq token/s | MFU vs ISA（非 pad） | MFU vs 4 线程 GEMM | 峰值 RSS |
|---|---|---|---|---|---|---|---|
| 动态形状 | 19.003 s | 2824 | 2824 | **148.6** | **0.358** | **0.560** | 3619 MB |
| `--pad-to 512` | 51.641 s | 2824 | 8192 | 54.7 | 0.132（非 pad）/ 0.383（packed） | 0.206 / 0.599 | 3789 MB |

学习器在动态形状下可以吃到测到的 FP32 GEMM 的一半以上。静态 pad 到 512 之后，**硬件仍有约 38% ISA / 60% GEMM 的 packed MFU**，但有效 token 只占 packed 的 34%，墙钟慢 2.7 倍。上 TPU 为了不重新编译，应当把 `--pad-to` 设在真实长度附近（本任务建议 256–384），不要设 768–1024。

## 4. 上一轮真实训练的墙钟拆分（`cpu-guided-v3`）

41 轮（第 65–105 步），`--threads` 默认 8，机器上还有 Limit-C 和存储引擎，load average 常见 8–15。循环墙钟（rollout + learn）**5410.1 s**，`summary.train_s=5619.4`（含中间评测）。

| 部分 | 合计 | 每轮平均 | 占循环墙钟 |
|---|---|---|---|
| 生成 `gen_s` | 3065.6 s | 74.8 s | **56.7%** |
| 学习 `learn_s` | 2047.4 s | 49.9 s | **37.8%** |
| 沙箱 `env_s` | 282.4 s | 6.9 s | **5.2%** |
| 生成的 completion token | 49,620 | 1,210 |  |
| 进入学习器的样本（优势非 0） | 1,160 | 28.3 |  |
| 峰值 RSS |  |  | 4934 MB |
| 轮与轮之间的 RSS（trim 之后） |  |  | 2489–2569 MB |

当时还没有记 prompt token，生成 / 学习 MFU 只能按长度范围估算（探针里平均 prompt = 162）：

| 假设 | 生成 MFU vs 1.229 ISA | vs 1.456 GEMM（8 线程） | 学习 MFU vs ISA | vs GEMM |
|---|---|---|---|---|
| 每段 completion 25 token，学习器 seq=200 | 0.097 | 0.082 | 0.273 | 0.231 |
| 每段 20–40 token，seq 180–250 | 生成 0.066–0.118 | 0.055–0.100 | 学习 0.246–0.342 | 0.207–0.288 |

和受控探针比：生成从约 0.20 ISA 掉到约 0.10，学习从 0.36 掉到约 0.27，方向符合当时的过载（生成时间和 load average 的相关系数是 0.70，见 `docs/guided_rl.md`）。**v3 端到端（生成+学习+沙箱）相对 8 线程 GEMM 大约只有 8–15% MFU**，其中一半以上墙钟是生成里的预填充，且被邻居作业拉长。

## 5. 若换到 L4 / TPU，MFU 会怎样（估算，不是测量）

下面不是实测。假设学习器能吃到设备峰值的 20%，生成（仍以预填充为主）吃到 5%——对动态形状的 HF 循环这已经算乐观；静态形状 + compile 之后学习器或许能到 20–40%。沙箱时间假定仍是每轮约 7 秒（子进程，不在加速器上）。

用一轮类似 v3 的工作量：约 8,000 prompt token + 1,200 新 token 的生成，约 6,000 seq token 的学习。

| 设备 | 学习器 20% 峰值时的 seq token/s | 生成 5% 峰值时的新 token/s（2N，含预填充会更慢） | 计算部分墙钟（估） | 加上 7s 沙箱之后 | 端到端相对峰值的 MFU（估） |
|---|---|---|---|---|---|
| 本机 CPU（已测，4 线程学习约 149 seq token/s） | 149（测到的） | 19.6 新 token/s（测到的） | 学习约 40s + 生成约 50–75s | 与今天类似，约 2 分钟 | 见 §3–4 |
| L4 BF16 121 TFLOPS | 8,150 | 6,120 | 大约 0.7 s + 1.5 s ≈ **2 s** | **约 9 s** | 计算 20% × 2/9 ≈ **4%** |
| v5e-1 BF16 197 TFLOPS | 13,300 | 9,960 | 大约 1–2 s 量级 | 仍约 **8–9 s** | 更低，除非沙箱缩短 |
| v6e-1 BF16 918 TFLOPS | 61,800 | 46,400 | 计算 <1 s | 几乎就是沙箱的 7 s | 端到端 MFU 会接近 0 |

关键含义：**不缩短或重叠沙箱，L4 上大部分墙钟会花在 `bash` 上，MFU 会看起来很差，即使学习器本身是健康的。** 1.5B preset（10 组 × 8 条、最多 4 步）沙箱次数大约是现在的 4 倍，这个问题更重。上加速器之前应做：

1. 把每轮的 `env_s` / `gen_s` / `learn_s` / MFU 记下来（已做）。
2. 生成与沙箱流水线化（一组在设备上生成时，另一组在跑命令）。
3. 中途 `process_solved` 少做或做便宜的检查（每次步后跑一遍 `verify_cmd` 会放大 `env_s`）。
4. 同一组 4 条轨迹第一步的 prompt 是相同的，已经在批里；跨步的前缀缓存还没有，每一步都会重新预填充。

L4 上若学习器真能到 20% 峰值，0.5B 的更新本身只需亚秒到 1 秒；1.5B 大约再乘 3，仍然可能比沙箱短。所以第一次 L4 训练的价值首先是**量出** GPU 上的真实拆分，而不是指望墙钟按 83 倍峰值比下降。

把 MFU 做上去的手段（按对这套栈的优先级）：

| 手段 | 作用 | 状态 |
|---|---|---|
| 显式 `use_cache=True` | 防止解码退化 6 倍 | 已做 |
| 日志里写 MFU 和分项时间 | 加速器上能立刻看到瓶颈 | 已做 |
| `--pad-to` / `--pad-prompt-to` | XLA/TPU 需要静态形状；过长会浪费 | 已做，CPU 上 512 会让生成慢 2 倍、学习慢 2.7 倍 |
| 沙箱与生成重叠、减少多余 verify | 加速器上最大的墙钟项 | **仍开放**，上 L4 前就该做 |
| `torch.compile`（GPU）或 `torch.compile(..., backend="tpu")` | 融合算子；动态形状会反复编译 | 未测 |
| 更大的 micro-batch / packing | 提高学习器占用 | 内存允许时再做；CPU 上无 ckpt 的 4×750 已经到 13 GB |
| 混合精度 bf16 | CPU 上未用；L4 原生支持；本机 BF16 GEMM 已到 3.4–4.0 TFLOPS | L4 preset 已是 bf16 |
| 梯度累积 | 等效更大 batch，不增峰值激活 | 未做，实现便宜 |
| 跨回合前缀缓存 | 削减生成里重复的预填充 | 未做 |
| 去掉热循环里的 `loss.item()` / `float(loss.detach())` | 否则 TPU/XLA 的异步队列会被掐断 | **仍开放**，上 TPU 前必须改 |

## 6. 其他开训前问题

| 项 | 状态 | 说明 |
|---|---|---|
| 验证器：用 `cp` 覆盖测试文件 | **已修复** | `fix_*` 改为内联 `python3 -c '...; assert ...'`，有回归测试 |
| 验证器：共享的 `/tmp` git 仓库 | **已修复** | 工作区在私有目录下，设 `GIT_CEILING_DIRECTORIES`；git 检查要求 toplevel == 工作区（`8d25959`） |
| 其余攻击面 | **风险** | 模型仍可把测试改成永真、改 `verify_cmd` 用到的文件、往沙箱外写（路径有前缀检查，但 SubprocessSandbox 不是安全边界）。DockerSandbox（`--network none`）才是隔离 |
| 解完以后又把结果改坏 | **仍开放** | 轨迹里常见：rename 完又改回去，或 `mkdir` 套一层。还没有“通过就停”或“通过后提交加分” |
| 内存：checkpoint 在 eval 模式下等于没开 | **已修复** | 学习器在 train 模式下开 checkpoint；探针 4×动态 + ckpt 峰值 3.6–3.8 GB；v3 峰值 4.9 GB |
| 内存：RSS 爬升 | **已修复** | 每轮 `gc` + `malloc_trim`；v3 轮间 2.49–2.59 GB，不再爬到 10–13 GB |
| 命令卡住 / 孤儿进程 | **已修复** | 超时后杀掉整个进程组；无交互环境变量；v3 里 >10 s 的步骤全部在 `generate`，env 为 0 |
| 评测每题只有 1 条贪心样本 | **仍开放** | 格子是 0/1。脚本已支持 `--temperature` / `--samples`，正式数字还没按这个重报 |
| 沙箱不是安全边界 | **风险** | 见上。加速器 VM 上也一样，除非改用 Docker |
| 数据：训练 / 留出是同一技能族、不同名字 | **已说明** | 诚实的留出仍是 0.60，相对 main ckpt-24 没有提升（`docs/guided_rl.md`） |
| 格式 vs 技能 | **部分** | 基座 0.40，训练后格式接近 1.0，delete/copy/rename/create 有过迁移；count / fix / 稳定的 git 还没有 |
| 课程学习 | **部分** | 10 个训练任务里已经混了简单和难的；没有按掌握程度做课程，也没有“解完就提交”的奖励 |
| 精度 | **已记录** | CPU fp32；L4 preset 是 bf16。本机 BF16 GEMM 更快，但数值尚无对照 |
| 种子 / 可复现 | **基本已修复** | CPU 上有过逐位对照和 checkpoint 续训测试；加速器上的 bf16 / SDPA 不保证逐位 |
| `N` 用成了 502.8M | **已修复** | 正确是 494.0M（不含 LoRA） |
| generate 的 KV cache | **已加固** | 见 §3.1 |
| 热循环里的 host sync（`.item()`） | **仍开放** | GPU 上只是小开销；TPU 上会打断 XLA 流水线 |
| 动态形状 | **部分** | 现在可以静态填充；默认仍是动态。TPU 必须开静态或 bounded dynamism |
| 指导轨迹的优势（v1 把失败样本往下打） | **已修复** | 现在只有 reference 移动，并有 LUFFY shaping（`4d63a17`） |
| EOS / 停止串 | **看起来对** | 在 `</action>` 处停，completion 里保留 EOS、去掉 pad |
| LoRA 作用范围 | **看起来对** | q,k,v,o,gate,up,down，与常见做法一致 |
| 留出 0.60、指导训练没有带来泛化 | **仍开放** | 见 `docs/guided_rl.md`。这是算法 / 奖励问题，不是 MFU 问题；低 MFU 只是让每次实验更贵 |

**上加速器之前建议先做的、而且便宜的事：**

1. 已经落地：MFU 日志、静态 padding、显式 KV cache、用对的 N。
2. **先做沙箱重叠或削减 verify**，否则 L4 数字会被 7+ 秒的 `bash` 淹没。
3. 实现“验证器一通过就结束回合 / 奖励立即提交”，既省步数（也省生成），也堵住“解完又改坏”。
4. 去掉学习器热循环里的 `float(loss.detach())`（先累积 tensor，再在一步结束时同步一次）。
5. 有积分之后：L4 上先跑 `scripts/probe_mfu.py --device cuda` 和 `--preset colab-1.5b --dry-run`，记下 GPU 上的 MFU 和 `env_s` 占比，再决定是否训 1.5B。
6. 正式报数字时用 `--samples 8 --temperature 0` 或低温采样，不要只用 0/1 格子。

## 7. TPU 路径（重新核对，不重复昨天的结论）

昨天 `docs/tpu_vs_gpu.md` 的结论是“第一次不要上 TPU”。今天多看到的事实：

- **Tunix GRPO 已经点名可以在单芯 v5e-1 上跑 Qwen3 0.6B 的 LoRA/全量**（[tunix examples/rl/README.md](https://github.com/google/tunix/blob/main/examples/rl/README.md) 资源表）。Tunix 支持 Qwen 2.5 0.5B，并且有 `scripts/grpo_demo_llama3_qwen2.py --model-version=Qwen/Qwen2.5-0.5B-Instruct --enable-lora`。这是 **Colab 实际提供的 SKU（`--tpu v5e1` / `v6e1`）上，唯一公开写明的 GRPO 配方**。
- **TorchTPU** 现在有正式的 [dynamic shapes / bounded dynamism](https://torchtpu.readthedocs.io/en/latest/dynamic_shapes/) 说明，以及 HF 文档里的 [static cache + `torch.compile` 生成](https://huggingface.co/docs/transformers/google_tpu)。动态形状不再是“完全不能跑”，但会按 128 token 分桶编译；我们这种每步 `(batch, seq)` 都在变的循环，不填充的话仍会反复编译。TorchTPU-Doctor 里，Qwen2.5-0.5B LoRA 在 v6e-1 上未填充的 eager 大约 70 s/step，修好后大约 1.3 s——这个数量级今天仍然适用。
- 我们的循环里还有 `float(loss.detach())`、Python 里的 advantage、每组不等长，直接搬到 XLA 仍然不健康。
- v5e-1 只有 **16 GB HBM**（L4 是 24 GB）。0.5B/1.5B bf16 + LoRA 应当放得下；7B 在没有量化的情况下很紧，而且 TorchTPU 的量化仍在推进。
- 峰值上 v5e-1 是 L4 的 1.6 倍，v6e-1 是 7.6 倍，但 §5 说明只要沙箱还是 7 秒，多出来的峰值几乎变不成更短的墙钟。

**若（也只有当）积分到账，实际会先跑什么：**

1. **先 L4，现有栈。** `colab run --gpu L4` + 已有的 `colab-1.5b --dry-run`（约 5–8 分钟）和 `scripts/probe_mfu.py --device cuda`。目的是测量，不是刷分：学习器 MFU、生成 token/s、`env_s` 占比、峰值显存。这是改动最小、能回答“这套循环在加速器上到底快不快”的路径。
2. **只有在 L4 证明奖励还在动、并且沙箱已经不是全部墙钟之后**，才值得为 TPU 花钱：  
   - **路径 A（改动中等）：** 本仓库 + `--pad-to 384 --pad-prompt-to 256` + 去掉 host sync + `torch.compile` + static cache，在 TorchTPU / v5e-1 或 v6e-1 上做一次有预算的 bring-up（把第一次编译也算进积分）。  
   - **路径 B（改动大、配方最成熟）：** 用 Tunix/JAX 重写策略与 GRPO，把我们的沙箱奖励接到他们的环境循环上。这是目前唯一“官方说可以在 v5e-1 上跑”的 GRPO。工作量是新栈，不是插旗标。
3. **现在不要开 TPU“试试看”。** 余额是 0；就算有积分，一次失败的动态形状试跑也会把 compile 时间做成账单。

未消耗积分的准备：`scripts/probe_mfu.py --device auto` 在有 CUDA 的机器上会走 GPU，没有则走 CPU。没有生成会实际开会话的 notebook。Tunix 演示需要 TPU 运行时，这里无法做本地 dry-run。

## 8. 推荐的下一步（有积分时）

1. 先做 §6 里还没做的便宜项（沙箱重叠、“通过就停”、去掉 `.item()`）。
2. `colab usage`，确认余额和 L4 的单位消耗速率。
3. L4：`probe_mfu.py --device cuda`，然后 `--preset colab-1.5b --dry-run`。看数字再决定是否做 20 轮 1.5B。
4. 把 TPU 留到路径 A 或 B 写完、并且 L4 已经证明这件事值得加速的时候。

本轮提交只加了测量与防护（MFU 日志、静态 padding、显式 KV cache、更正后的 N）。没有新的训练，也没有推远程。
