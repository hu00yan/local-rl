# 上 GPU 前的检查清单（Colab）

GPU 很少，所以规则是：**能在 CPU 上验证的，全部先在 CPU 上验证完**。下面每一项都要在 box 上打勾，才能开 Colab GPU 会话。

## A. 本地（CPU）必须通过
- [x] `python -m pytest -q` 全绿（含 `tests/test_grpo.py`：优势估计、Dr.GRPO/GRPO 归一化、clip、padding 不变性、队列陈旧度、只更新 LoRA、种子决定性、checkpoint 续训逐位一致）
- [x] `python scripts/train_grpo.py --preset cpu --dry-run`：生成时的 logprob 与训练时重算的差 < 1e-3（实测 1.5e-5）；强制学习一步会改变 LoRA；checkpoint 往返完全一致
- [x] 真实 CPU 训练跑过若干迭代，有 reward/loss 日志、峰值内存和耗时（见 `docs/p1_cpu_results.md`）
- [x] `colab/build_job.py` 生成的 `colab/job.py` 在本地用 `LOCALRL_JOB_LOCAL=1 ... --preset cpu --dry-run` 跑通，并能用 `colab/fetch_artifact.py` 从日志里解出结果
- [x] 打包前 `git status` 干净（job 会写入 commit 号；带 `-dirty` 说明有未提交改动）

## B. 第一次 GPU 会话（只做这些）
1. `colab usage`：看余额和消耗速率（不会开会话）。
2. 构建：`python colab/build_job.py --out colab/job.py`
3. **GPU 冒烟测试（约 5 分钟）**：`colab run --gpu L4 --timeout 900 colab/job.py --preset colab-1.5b --dry-run > runs/colab-dry.log 2>&1`
   - 期望：`checks` 全为 true / < 1e-3，`cuda_max_mem_gb` 远低于 22GB，输出了 `s_per_iter`。
   - 不通过就停下来，回到 CPU 上修。
4. **第一次真训练**：`colab run --gpu L4 --timeout 900 colab/job.py --preset colab-1.5b --tasks all --iters 20 --eval-every 10 > runs/colab-1.log 2>&1`
5. `python colab/fetch_artifact.py runs/colab-1.log runs/colab-1`，结果只存在本地。
6. `colab run` 结束后会自动释放 VM；再用 `colab sessions` 确认没有残留会话（有的话 `colab stop -s <name>`）。

## C. 注意
- T4 没有原生 bf16：用 T4 时加 `--dtype float16`，或者直接选 L4（推荐，24GB，支持 bf16）。
- `colab run` 默认 30 秒没有输出就判失败；训练每次迭代都会打印，但模型下载和 pip 时可能比较安静，所以用 `--timeout 900`。
- 7B QLoRA（`--preset colab-7b-qlora`）需要 bitsandbytes 和 CUDA；第一次不要跑，等 1.5B 证明 reward 能动之后再上。
- 不传任何密钥：任务都在 VM 上的沙箱里执行，不需要 HF token（Qwen2.5 是公开模型）。

## D. 第一次 GPU 运行的预算估计（L4；是估算，误差约 ±50%）
依据：CPU 上 0.5B 每次迭代生成约 600 个 token、每轮平均约 20 个 token（在 `</action>` 处停止）。L4 上 1.5B bf16 的 HF generate，按批量 8、每个 decode 步约 30–40ms 估算。
| 步骤 | 内容 | 估计 GPU 分钟 |
|---|---|---|
| 冒烟测试 `--dry-run` | pip（约 2–3 分钟）+ 下载 3GB 模型（约 1 分钟）+ 检查 | 5–8 |
| 首次训练 `colab-1.5b --tasks all --iters 20 --eval-every 10` | 每次迭代：10 组 × 8 个 episode × ≤4 步，rollout 约 40–60 秒，学习约 5–10 秒；20 次迭代约 20–25 分钟；3 次评测约 3 分钟；安装和下载约 4 分钟 | 30–35 |
| **合计** | | **约 35–45 分钟 L4** |
跑之前先用 `colab usage` 看 L4 每小时消耗多少计算单元，再乘以上面的时间。

## E. 2026-11-26 当晚的积分检查（只读，未开会话）
```
$ colab usage
Current balance: 0.00 compute units
Usage rate: 0.00/hr
Active assignments: 0
$ colab sessions
[colab] No active sessions found on server.
```
按硬规则：**余额不足，跳过 GPU/TPU 运行**。TPU 也不作为替代方案，见 `docs/tpu_vs_gpu.md`。积分到账后从上面的 B.1 重新开始。
