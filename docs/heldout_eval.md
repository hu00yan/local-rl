# 留出评测（2026-11-26，Asia/Shanghai）

冻结贪心评测（温度 0，不更新权重）：Qwen2.5-0.5B-Instruct，基座 / `runs/cpu-control/ckpt-24`（lr=0） / `runs/cpu-main/ckpt-24`（已训练 LoRA）。任务分三组，每组 10 个，都**不和另外两组共用 id**；`--tasks all` 仍然只有原来的 10 个训练任务。

- 训练组：5 个课程任务 + 5 个玩具任务（P1 用的那 10 个）
- 留出组：同一类技能、不同文件名和数字（如 `touch_ready`、`fix_mul`、`count_items`、`git_first`）
- 生成组：`generate_tasks(n=10, seed=0)`，程序化变体

评测脚本：`scripts/eval_policy.py`。墙钟 713.4 秒。对照组与基座在所有格子上数字完全相同（lr=0 没改权重）。步数上限 2 和 8 **没有改变任何一个任务的对错**，只提高了基座/对照的格式率。

## 成功率（贪心，每任务 1 条）

| 策略 | 集合 | ≤2 步 成功 / 格式 | ≤8 步 成功 / 格式 |
|---|---|---|---|
| 基座 / 对照 | 训练 | 0.40 / 0.76 | 0.40 / 0.88 |
| 基座 / 对照 | 留出 | 0.40 / 0.69 | 0.40 / 0.84 |
| 基座 / 对照 | 生成 | 0.40 / 0.62 | 0.40 / 0.81 |
| 已训练 | 训练 | **0.70** / 1.00 | 0.70 / 1.00 |
| 已训练 | 留出 | **0.70** / 1.00 | 0.70 / 1.00 |
| 已训练 | 生成 | **0.70** / 1.00 | 0.70 / 1.00 |

训练组 ≤2 步的 0.40 → 0.70 与 P1 记录一致（基座就会的：`touch_done`、`mkdir_out`、`write_42`、`copy_file`；训练后新过：`delete_tmp`、`fix_add`、`rename_ext`）。

## 留出组逐项（≤2 步；8 步相同）

| 任务 | 技能类 | 基座 / 对照 | 已训练 | 说明 |
|---|---|---|---|---|
| touch_ready | touch | 1 | 1 | 基座就会 |
| mkdir_work | mkdir | 1 | 1 | 基座就会 |
| write_99 | write-number | 1 | 1 | 基座就会 |
| delete_old | delete | 0 | 1 | 真的会了：`rm -f old.bak` |
| copy_notes | copy | 0 | 1 | 真的会了：`cp memo.txt memo.copy`（基座发出非法 `"type":"copy"`） |
| rename_ext_bak | rename | 0 | 1 | 真的会了：`${f%.log}.txt` |
| fix_mul | fix-binop | 0 | 1* | *当时的验证器有漏洞，见下 |
| create_bye | exact-content | 1 | 0 | **回退**：基座会 `echo goodbye moon > farewell.txt`，训练后只会 `touch farewell.txt` |
| count_items | count-rows | 0 | 0 | 乱算 `head`/`wc`，常常不写 `n.txt` |
| git_first | git-commit | 0 | 0 | 基座发出非法 `"type":"git"`；训练后只会反复 `git init` |

生成组是同一张图：新过的是 delete / copy / rename / fix*；`gen_create_0_7` 从基座的 1 回退到 0（只 `touch`）；count 和 git 仍然是 0。

## 验证器漏洞（已经修好）

看了 `traces.jsonl` 之后可以确定：`fix_add`、`fix_mul`、`gen_fix_0_6` 的“成功”都是把有 bug 的源文件 **cp 到可见的 `test_*.py` 上**。原来的 `verify_cmd` 是 `python3 test_*.py`，被覆盖之后测试文件只剩函数定义，退出码 0，断言从来没有跑过。

所以 P1 和这次评测里写的 0.70，都含了 1 个水分：

- 训练组真实提升更接近 **0.40 → 0.60**（`delete_tmp`、`rename_ext` 是真的；`fix_add` 不是）
- 留出组真实结果更接近 **0.40 → 0.60**（delete / copy / rename 是真的；`fix_mul` 不是），而且还丢掉了 `create_bye`

已经改成用内联 `python3 -c 'from … import …; assert …'` 做验证，可见测试文件被覆盖不再能过。`tests/test_heldout.py` 里有回归测试。脚本策略仍然能解这些题。

## 老实的判断

- **不只是背下了那 10 道训练题**：同类、不同名字的留出/生成任务上，delete / copy / rename 会了。这是技能族迁移。
- **很大一部分仍然是格式 + 合法动作类型**：基座经常发 `"type":"git"|"copy"|"run_script"`，被解析成无效动作；训练后格式率 1.0，且会用 `bash` + `cp`/`rm`/`mv`。
- **更难的题没有动**：精确文件内容（训练后甚至变差，塌缩成 `touch`）、数行、git add+commit。把步数从 2 加到 8 也没有救回来。
- 因此加了**与格式无关的过程奖励**（中途验证器已通过、工作区文件集合发生变化），降低了格式奖励，并把每局步数增到 4，在 CPU 上做一次短再训练（`--max-train-s 5400`）。结果见下一节。

评测原始文件（不入库）：`runs/heldout-eval/summary.json`、`eval.jsonl`、`traces.jsonl`。

## 再训练（过程奖励，CPU，2026-11-26 23:26 – 11-27 00:47，Asia/Shanghai）

从 `runs/cpu-main/ckpt-24` 续训 40 次迭代（第 25–64 步），写入 `runs/cpu-process/`。设置：`--format-reward 0.02 --process-solved 0.4 --process-delta 0.05 --max-steps 4 --groups-per-iter 5 --max-train-s 5400`，任务仍是原来的 10 道训练题（不含留出/生成）。验证器漏洞已在开训前修好。没有开任何 GPU/TPU 会话。

训练循环 4808.6 秒（未碰到 5400 秒上限；`summary.json` 里的 `s_per_iter=75.1` 把续训前的 24 次也算进了分母，不可用）。40 次新迭代平均约 120 秒，主要是因为几次过长的 rollout：第 31 次 277 秒、第 43 次 655 秒、第 47 次 438 秒、第 63 次 202 秒。峰值 RSS **13647 MB**（16GB 的机器已经很紧）。训练中的成功率（温度 0.8 的 rollout）在第 25–64 次平均 0.63，格式率平均 0.92，没有向上的趋势（25–36：0.65 / 0.95；37–48：0.64 / 0.92；49–60：0.60 / 0.90；61–64：0.60 / 0.89）。过程奖励会抬高回报数值，不能直接跟 P1 的 reward 曲线比。

训练当中的贪心评测（训练组、最多 4 步）一直是 **0.60**：

| 步 | 成功 / 格式 | 变化（相对续训前、已修验证器后的 0.60） |
|---|---|---|
| 24（before） | 0.60 / 1.00 | `fix_add=0`（漏洞已堵）、`create_hello=0`、`rename_ext=1` |
| 36、48、60、64（after） | 0.60 / 0.93–0.94 | `create_hello` 回到 1；`rename_ext` 掉到 0；`fix_add` / `count_lines` / `git_commit` 仍是 0 |

### 冻结贪心评测：`ckpt-64` vs 再训练前的 `cpu-main/ckpt-24`

`scripts/eval_policy.py`，温度 0，墙钟 235 秒。步数上限 2 和 8 仍然不改变对错。下面是 ≤2 步。已训练列是修验证器**之前**的账面数字（`fix_*` 带水分）；过程列是堵上漏洞之后的真实结果。

| 集合 | 基座 / 对照 | 再训练前（账面） | 再训练前（去掉假的 fix_*） | 过程奖励后再训练（ckpt-64） |
|---|---|---|---|---|
| 训练 | 0.40 / 0.76 | 0.70 / 1.00 | **0.60** | **0.60** / 0.89 |
| 留出 | 0.40 / 0.69 | 0.70 / 1.00 | **0.60**（还丢掉了 create） | **0.60** / 0.89 |
| 生成 | 0.40 / 0.62 | 0.70 / 1.00 | **0.60**（丢掉 gen_create） | **0.60** / 0.89 |

相对再训练前的 LoRA，三组上都是同一组对换（≤2 和 ≤8 相同）：

| 技能 | 训练组 | 留出组 | 生成组 | 说明 |
|---|---|---|---|---|
| create / 精确内容 | `create_hello` 0→1 | `create_bye` 0→1 | `gen_create_0_7` 0→1 | **真的回来了**：`echo -e "hello world" > hello.txt`（以及 farewell / token-0-7 的对应写法） |
| rename | `rename_ext` 1→0 | `rename_ext_bak` 1→0 | `gen_rename_0_8` 1→0 | **丢掉了**：第一条就发出无法解析的动作，被当成 submit |
| fix-binop | `fix_add` 1→0 | `fix_mul` 1→0 | `gen_fix_0_6` 1→0 | 不是变差，是验证器不再被 `cp src test` 骗过；模型也没有学会真的改函数 |
| count / git | 仍为 0 | 仍为 0 | 仍为 0 | count 还是把表头或首行写进答案文件；git 比以前多走了 `git config init.defaultBranch`，但仍然没有 add/commit |

delete / copy / touch / mkdir / write-number 三组都还在。

### 再训练的判断

- **总成功率没有提高。** 在已经诚实记分的前提下，训练 / 留出 / 生成都是 0.60，跟续训前一样。过程奖励没有把 count 或 git 带起来，也没有把 fix 练成真会改代码。
- **`create_*` 的回退被纠正了，而且泛化了**：训练题、留出题、生成题都会写准确内容，不是只靠 `touch`。这是这次再训练唯一清楚的收获。
- **代价是 rename 族塌掉**，并且格式率从 1.00 降到 0.89（≤2 步）/ 0.95（≤8 步）。把格式奖励降到 0.02 以后，模型在 rename / 部分 fix 上又开始输出不合法动作。
- 更长的 episode（4 步训练、8 步评测）和中途验证器奖励，都没能推动 count 或 git。
- 内存仍在涨（10 GB → 13.6 GB），偶发 rollout 卡住 3–11 分钟，以后若再在 CPU 上加长训练需要先查命令超时和沙箱。

过程评测原始文件（不入库）：`runs/heldout-eval-process/summary.json`、`eval.jsonl`、`traces.jsonl`；训练日志与 checkpoint 在 `runs/cpu-process/`（同样不入库）。
