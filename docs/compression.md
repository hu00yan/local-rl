# 压缩候选：32GB M1 Pro 上能跑的最大模型 + LoRA（调研笔记，2026-11-26）

只列出今天实际打开/检索到的来源。标 **[未验证]** 的是推断或需要上机实测。

## 内存预算（先算账）
- M1 Pro 32GB 是统一内存，GPU 默认可用的 wired 上限大约是总内存的 2/3～3/4（约 21～24GB），可以用
  `sudo sysctl iogpu.wired_limit_mb=<N>` 调高 **[未验证：上限值和该 sysctl 在你的 macOS 版本上的表现需实测]**。
- 解码速度上界 ≈ 内存带宽 / 每 token 需读取的权重字节数。M1 Pro 带宽约 200GB/s →
  17GB 权重约 ≤10 tok/s，6GB 约 ≤30 tok/s **[估算，非实测]**。
- 训练 LoRA 还要额外放激活、优化器状态和 KV cache，所以训练时的权重最好 ≤ ~12GB。

## 候选 1：27B 低位量化（最稳）
| 方案 | 大小 | 质量证据 | 来源 |
|---|---|---|---|
| Qwen3.8-27B GGUF `Q4_K_M` | ~17GB | Terminal-Bench 2.1 / GPQA / IFBench 与 BF16 基本持平；2-bit `UD-Q2_K_XL`（10.7GB）有明显但可用的下降；1-bit 崩溃 | Quesma, "Benchmarking Qwen3.8 27B quantizations" (2026-08-26) https://quesma.com/blog/qwen38-27b-quantizations-benchmarked/ |
| Qwen3.8-27B MLX 3-bit | ~12.9GB | 模型卡给出 ARC-Easy 0.585 / HellaSwag 0.485 | https://huggingface.co/nace-ai/Qwen3.8-27B-MLX-3bit , https://huggingface.co/majentik/Qwen3.8-27B-MLX-3bit |
| Qwen3.8-27B MLX 2-bit | 更小 | 检索结果称更弱、有循环输出现象 **[未逐条核实]** | https://huggingface.co/majentik/Qwen3.8-27B-MLX-2bit |

结论：**推理**用 Q4_K_M（17GB，32GB 机器上刚好放得下 + 适中上下文），**本地 LoRA 训练**用 MLX 3-bit（12.9GB）做 QLoRA 式训练（mlx-lm 支持在量化模型上训 LoRA **[需确认对 Qwen3.8 架构的支持]**）。

## 候选 2：“27B 压到很小但能力基本保留”——可能是你说的那家公司
**PrismML — Ternary Bonsai 2.5 27B**（基于 Qwen3.8-27B，三值权重 −1/0/+1，约 **5.9GB**）
- SWE-bench Verified 75.6（原版 Qwen 80.6），AppWorld 90.5（略低于原版）；Apache-2.0；支持 llama.cpp 与 Mac 上的 MLX。
- 来源：The Decoder (2026-11-25) https://the-decoder.com/prismml-squeezes-an-agent-based-coding-model-with-27-billion-parameters-into-5-9-gb/ ；
  模型 https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit ，https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF ；文档 https://docs.prismml.com/models/bonsai-2-5-27b
- 注意：MLX 包需要自带 loader（含 Hadamard 变换），所以**在它上面训 LoRA 能否直接用 mlx-lm 不确定 [未验证]**；可能要把 LoRA 挂在反量化后的线性层输出上。

**ByteDance — Pistis-9B**（另一种“27B→9B”：用 27B 老师做在线策略蒸馏 + RL，交替进行，即 IDRL）
- 9B 学生（基于 Qwen3.5-9B）在多数多模态/搜索基准上超过原 9B，部分接近 27B。是**蒸馏**，不是剪枝。
- 来源：https://pististeam.github.io/ ，技术报告 https://doi.org/10.48550/arxiv.2609.28554
- 对我们有用的是**方法**：OPD（学生自己采样、老师逐 token 打分）↔ RL 交替。这正好可以用在“本地小模型 / 技能层”从大模型 API 学习上。

**[不确定]** 你记得的“27B→9B”到底是 PrismML（按体积算像 9B 以下）还是 Pistis（真 9B 参数）或别家，我没找到第三个直接匹配的；检索到的剪枝研究显示稠密模型剪 50% 会明显退化（https://arxiv.org/abs/2611.01133），MoE 的专家剪枝（REAP）要稳得多。

## 候选 3：稀疏注意力（只对长上下文有用，且大多要“原生训练”）
- **DeepSeek Sparse Attention (DSA, V3.2)**：FP8 lightning indexer 给 KV 打分，每个 query 只看 top-2048 token，O(L²)→O(Lk)。
  https://www.lmsys.org/blog/2025-09-29-deepseek-V32/ ，https://vllm.ai/blog/2025-09-29-deepseek-v3-2
- **NSA（Native Sparse Attention）**：压缩 + 块级 top-k + 滑窗，64K 解码最高 11.6× 加速。https://arxiv.org/html/2502.11089
- **MoBA**（Moonshot）：无参数的块路由注意力。概述 https://blog.tilderesearch.com/blog/sparse-attn
- **局限**：这些需要模型本身用该注意力训练（或至少继续训练）；Qwen3.8-27B 不能直接“开”稀疏注意力。现成的内核主要是 CUDA（FlashMLA / vLLM / SGLang），**MLX 上是否有可用实现 [未验证]**。Mac 本地短期内更现实的长上下文省内存手段是 KV cache 量化 + 滑窗。

## 推荐组合（P1 起点）
1. 推理（Mac）：Bonsai 2.5 27B（5.9GB）作为“外层大模型”的本地选项 → 剩下 >15GB 给 KV cache、技能层和录制器。
2. 训练（Mac 小步 / Colab 大步）：
   - 技能层（adapters/ 里的 critic / reranker / proposer）是**与基座无关的小模型**，Mac 上流式训练（Stream-X / AVG 思路）。
   - 基座 LoRA 作为“缓存”，在 Colab GPU 上从经验日志重新生成（换基座就重训 LoRA，经验日志不变）。
3. 用 Pistis 式 OPD↔RL 交替，让本地小模型从 API 大模型蒸馏 + 从沙箱奖励学习。
