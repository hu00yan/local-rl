> 2026-11-27 更新：开训前的测量和重新核对见 [`docs/mfu_audit.md`](mfu_audit.md)。积分仍是 0.00。Tunix 在 v5e-1 上已有 Qwen GRPO 配方，TorchTPU 也有静态 cache / bounded dynamism；**第一次有积分时仍建议先跑 L4**，原因在新文档里，不重复这里的措辞。

# TPU vs GPU：第一次加速器实验怎么选（2026-11-26，Asia/Shanghai）

结论先写在前面：

**不要把第一次加速器实验放在 TPU 上。** 现有的 PyTorch + peft LoRA + GRPO 训练器，低风险路径是 Colab **L4 GPU**（bf16）。TPU 不是“换个 flag 就能更快”，要么要做不小的 TorchTPU 适配（动态形状会把速度打穿），要么要整段改写成 JAX/Tunix。在积分够用之前，这两条都不该拿来试。

**今晚的积分：`colab usage` 显示余额 0.00 compute units，消耗 0.00/hr，无活动会话。按计划跳过一切 GPU/TPU 运行，一个会话都没有开。** 等积分到账后，按 `docs/gpu_checklist.md` 先做 L4 1.5B dry-run（约 5–8 分钟），再考虑一次 30–35 分钟的训练。

## 1. 这套 CLI 实际能申请什么

只读检查了 `/home/box/.local/bin/colab new --help` 和 [google-colab-cli 会话文档](https://github.com/googlecolab/google-colab-cli/blob/main/docs/01_session_management.md)。没有为此开过任何会话。

| 旗标 | 支持的 SKU |
|---|---|
| `--gpu` | T4、L4、G4、H100、A100 |
| `--tpu` | `v5e1`（V5E1）、`v6e1`（V6E1） |

文档里还提到过历史 SKU `V2-8`，但 CLI 在申请前就会拒掉不在列表里的值（曾经出现过拼写错误被静默映射到 A100/v6e1 的问题，现已改成先校验）。L4 / v5e1 / v6e1 只有一种内存规格，`--high-mem` 会被忽略。

Colab 现在提供的 TPU 是**单芯** v5e-1 / v6e-1，不是多芯 pod。

## 2. 我们现在的训练器是什么形态

- PyTorch `transformers` 生成（变长、左 padding、在 `</action>` 处停止）
- peft LoRA，只更新 adapter
- 自定义 Dr.GRPO / GRPO / RLOO：按组采样、变长 completion 重算 logprob、PPO clip、可选 KL
- 训练循环里会把 loss 打成 Python 标量（`.item()` / `float(...)`），micro-batch 形状随 rollout 变化

这是典型的“为 GPU 写的动态形状 RL 循环”，不是为 TPU 编译器写的静态形状循环。

## 3. 在 TPU 上跑这条栈，实际要过几道坎

**并不是完全没有 PyTorch 路径。** 2026 年的 [TorchTPU](https://huggingface.co/docs/transformers/google_tpu) 已经让 `transformers` 可以 `device_map="tpu"` 做生成；Hugging Face 也写过 [原生 TPU 支持](https://huggingface.co/blog/hf-torchtpu)。peft 对 `torch.accelerator` 的设备探测有过修复（否则 `infer_device()` 会在 TPU 上默默回到 CPU，见 peft#4101 / PR #4099）。有人在 Cloud TPU **v6e-1** 上对 Qwen2.5-0.5B-Instruct + LoRA 做过 SFT 剖析（[TorchTPU Doctor](https://github.com/jigyasa-grover/TorchTPU-Doctor)）。

但这些材料同时说明，**把现有循环原样搬过去风险很高**：

- Hugging Face 文档写明：TPU 上的 **training 和 quantization 集成仍在进行中**；动态形状会触发重新编译，逐步变长的 generate 会变慢，需要 static cache / 固定形状。
- 同一份 v6e-1 剖析里，**未做填充和编译的 naive LoRA 移植** 比修好之后慢一到两个数量级（他们的 6-step eager 审计从约 70s 降到约 1.3s；`torch.compile` 在动态形状下甚至到过约 47s/step）。我们的 GRPO rollout 几乎每步都是新的 (batch, seq) 形状。
- 训练循环里的 `loss.item()`、mask 上的 host sync，在 TorchTPU 上会把异步队列掐断。
- Colab 只有单芯。Tunix 自己的 GRPO 资源表里，不少 1B+ 设置写的是 **v5e-4**；单芯能跑的公开配方（例如 Qwen3 0.6B、Gemma 3 1B-IT）是 **JAX + Tunix + Qwix**，不是 PyTorch+peft。
- 成熟的 TPU GRPO+LoRA 示例（[Tunix GRPO](https://github.com/google/tunix/blob/main/examples/rl/README.md)、[grpo_gemma 笔记本](https://github.com/google/tunix/blob/main/examples/grpo_gemma.ipynb)）是另一套栈。要用它们，等于重写策略、LoRA 注入、生成和训练循环。

所以：不存在“低风险、不重写、还明显更省样本或更省积分”的 TPU 路径。TPU 可能在未来更好，但那是单独的阶段，不是今晚的第一次实验。

## 4. 为什么第一次应该用 L4 而不是 T4 或 TPU

- L4：24GB，原生 **bf16**，与已经写好的 `colab-1.5b` preset 一致。
- T4：没有原生 bf16，必须 `--dtype float16`，不是首选。
- TPU：见上一节；要用现有代码就得赌动态形状和未完成的 training 集成；要用对的栈就得 JAX 重写。

预算（积分到账后，沿用 `docs/gpu_checklist.md`）：L4 dry-run 约 5–8 分钟；第一次 1.5B 训练（20 iter）约 30–35 分钟；合计约 35–45 分钟。不要一开始就上 7B 或开第二次长训练，除非 1.5B 的 reward 明显动了，而且剩余积分看起来还宽裕。

## 5. 决定（今晚执行）

1. **不开 TPU 会话**，包括“只是试试能不能跑”。
2. **也不开 GPU 会话**：余额是 0.00 compute units。
3. 本地 CPU 工作照常（留出评测、macOS 打包、文档）。
4. 积分到账后的第一件事：L4 + `--preset colab-1.5b --dry-run`，通过后再做一次短训练。若以后要认真做 TPU，另开一个阶段：要么把 GRPO 收成静态形状并在 TorchTPU 上做一次有预算的 bring-up，要么迁到 Tunix/JAX。两条都不是今晚的范围。
