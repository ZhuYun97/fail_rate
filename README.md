# Fail Rate 评测流程

本项目用于计算多模态大模型（VLM）在一个数据集上的 **失败率（Fail Rate）**：
对每道题目让待评测模型多次采样作答，再用一个更强的「裁判模型」逐一判断答案是否正确，
最终每条样本得到一组 0/1 分数（0 = 答对，1 = 答错），据此可统计每题的失败率，
用于数据筛选、难度分级、难样本挖掘等用途。

整个流程分为两个阶段：

1. **Rollout（采样作答）** —— `Rollout.py`
2. **Verify / Scoring（裁判打分）** —— `FailRateScorer.py`

两个阶段都基于 [vLLM](https://github.com/vllm-project/vllm) 做批量推理，并通过 Shell 脚本
配合 Slurm（`srun`）+ Apptainer 容器做分片并行。

---

## 目录结构

| 文件 | 作用 |
|------|------|
| `Rollout.py` | 阶段一：加载数据集，用待评测 VLM 对每道题采样 N 次，输出包含 `rollout` 字段的结果 |
| `FailRateScorer.py` | 阶段二：用裁判 LLM 对比每个 rollout 与参考答案，写入 `judge` 和 `score` |
| `calculate_failscore.py` | 阶段三：逐条聚合 rollout 的 `score`，追加 `fail_score`（流式读写，支持拼接的多个 JSON 数组） |
| `summarize_failscore.py` | 阶段四（薄汇总层）：读取已带 `fail_score` 的结果，输出数据集级 Fail Rate 统计，不重算 |
| `main_rollout.sh` | 阶段一的批量入口：把输入切成 `CHUNKS` 个分片，并行提交多个 rollout 任务 |
| `single_rollout1.sh` | 单个分片的 rollout 执行脚本（含失败重试，最多 20 次） |
| `main_verify.sh` | 阶段二的批量入口：对每个分片结果并行提交裁判任务 |
| `single_verify1.sh` | 单个分片的裁判执行脚本（含失败重试，最多 5 次） |

---

## 数据格式

### 输入

支持 `.jsonl` / `.json` / `.parquet`。每条样本是一个对象，关键字段：

- `question`：题目文本（必需）
- `image_path`：图片路径（可选，多模态题目）
- `answer` 或 `original_answer`：参考答案（裁判阶段使用）

也兼容 ShareGPT 风格（`conversations` / `messages`），脚本会自动抽取
`question` 与 `image_path`（见 `extract_sharegpt_entry`）。

### Rollout 阶段输出

在每条样本上新增 `rollout` 字段：

```json
{
  "question": "...",
  "rollout": [
    { "sample_id": 0, "response": "模型第 1 次作答..." },
    { "sample_id": 1, "response": "模型第 2 次作答..." }
  ]
}
```

### Verify 阶段输出

为每个 rollout 追加裁判结果：

```json
{
  "rollout": [
    {
      "sample_id": 0,
      "response": "...",
      "judge": "Analysis: ...\nJUDGMENT: DIFFERENT",
      "score": 1.0
    }
  ]
}
```

- `score = 0.0`：裁判判定为 EQUIVALENT（答对）
- `score = 1.0`：裁判判定为 DIFFERENT（答错）
- `score = null`：裁判输出无法解析

某题的 **Fail Rate** 即该题所有 rollout 中 `score == 1.0` 的比例。

---

## 运行流程

### 阶段一：Rollout

`Rollout.py` 主要参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input_file` | `math.jsonl` | 输入数据集 |
| `--output_file` | `math.jsonl` | 输出结果（JSON） |
| `--model_path` | qwen2.5vl-7b | 待评测 VLM 路径 |
| `--tensor_parallel_size` | 1 | 张量并行 GPU 数 |
| `--metrics_sample_size` | 5 | 每题采样次数 N |
| `--generation_size` | 8192 | 最大生成 token 数 |
| `--temperature` / `--top_p` | 0.7 / 0.95 | 采样参数 |
| `--chunks` / `--index` | 1024 / 0 | 把数据集切成 `chunks` 份，本进程只处理第 `index` 份 |

批量启动（把 `FILE.jsonl` 切成 `CHUNKS` 个分片并行跑）：

```bash
bash main_rollout.sh <FILE> <CHUNKS>
# 例：bash main_rollout.sh math 8
# 读取  ./processed_jsonl/math.jsonl
# 输出  ./rollout_results/math/{0..7}.json
```

`main_rollout.sh` 会循环调用 `single_rollout1.sh`，后者通过 Slurm
（`srun -p raise --gres=gpu:4`）在 Apptainer 容器内执行 `Rollout.py`，
并带有「输出文件不存在则重试，最多 20 次」的容错逻辑。

### 阶段二：Verify / Scoring

`FailRateScorer.py` 主要参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input_file` | `math_with_rollouts.jsonl` | 阶段一的输出 |
| `--output_file` | `math_with_failscores.jsonl` | 带分数的最终结果 |
| `--model` | Qwen3-30B-A3B-Instruct-2507 | 裁判模型路径 |
| `--tensor_parallel_size` | 4 | 张量并行 GPU 数 |
| `--generation_size` | 8192 | 裁判最大生成 token 数 |
| `--temperature` | 0.6 | 裁判采样温度 |

批量启动（对每个分片结果并行打分）：

```bash
bash main_verify.sh <FILE> <CHUNKS>
# 例：bash main_verify.sh math 8
# 读取  ./rollout_results/math/{0..7}.json
# 输出  ./verify_results/math/{0..7}.json
```

裁判逻辑（见 `create_comparison_prompt`）：把「题目 + 参考答案 + 模型回答」
喂给裁判模型，要求其输出固定两行格式，最后一行为
`JUDGMENT: EQUIVALENT` 或 `JUDGMENT: DIFFERENT`，脚本据此解析为 0/1 分。
答案抽取支持 `\boxed{}`、`<answer>...</answer>`、`Answer:` 等多种格式。

### 阶段三：逐条聚合 `fail_score`

`calculate_failscore.py` 把每条样本所有有效 rollout 的 `score` 取均值，
追加为 `fail_score`（rollout 缺失或无有效分数时写 `null`）。它是**流式读写**，
不把整个文件载入内存，并保留根为 `{"data": [...], ...}` 时的其它顶层字段。

> 它**只接收单个文件**。但 `single_verify1.sh` 产出的是 `./verify_results/math/{0..N}.json`
> 一堆分片。好在该脚本支持「一个文件里多个拼接的 JSON 数组」，所以直接 `cat` 合并即可，
> 无需写合并代码：

```bash
cat ./verify_results/math/*.json > ./verify_results/math_all.json

python calculate_failscore.py \
  ./verify_results/math_all.json \
  ./fail_rate/math.jsonl
# 可选：--drop_rollout 瘦身输出；--skip_when_missing 跳过无分数样本
```

### 阶段四：数据集级汇总（薄层）

`summarize_failscore.py` **不重算**，只读取上一步已带 `fail_score` 的结果，
输出数据集级统计。`--input` 可传单文件，也可传目录（自动读取目录下全部 `*.json`/`*.jsonl`）。

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input` | （必填） | 已带 `fail_score` 的文件或目录 |
| `--summary_file` | 无 | 可选，把汇总另存为 JSON |

```bash
python summarize_failscore.py \
  --input ./fail_rate/math.jsonl \
  --summary_file ./fail_rate/math_summary.json
```

输出包含：题目总数、参与统计数、未打分数、平均 Fail Rate、
全错题数（`fail_score == 1.0`）、全对题数（`fail_score == 0.0`）。

### 端到端

```bash
# 1. 采样作答
bash main_rollout.sh math 8

# 2. 裁判打分
bash main_verify.sh math 8

# 3. 合并分片 + 逐条聚合 fail_score
cat ./verify_results/math/*.json > ./verify_results/math_all.json
python calculate_failscore.py ./verify_results/math_all.json ./fail_rate/math.jsonl

# 4. 数据集级 Fail Rate 汇总
python summarize_failscore.py --input ./fail_rate/math.jsonl \
  --summary_file ./fail_rate/math_summary.json
```

---

## 完整示例 Case

假设处理一道数学题，`--metrics_sample_size 2`（每题采样 2 次）。

**① 输入** `./processed_jsonl/math.jsonl`（一行一条）：

```json
{"question": "一个长方形长 8 cm、宽 3 cm，求面积。", "answer": "24"}
```

**② Rollout 后** `./rollout_results/math/0.json`（采样 2 次，第 2 次答错）：

```json
[
  {
    "question": "一个长方形长 8 cm、宽 3 cm，求面积。",
    "answer": "24",
    "rollout": [
      { "sample_id": 0, "response": "<think>面积 = 长 × 宽 = 8 × 3</think><answer>24</answer>" },
      { "sample_id": 1, "response": "<think>8 + 3 = 11</think><answer>11 cm²</answer>" }
    ]
  }
]
```

**③ Verify 后** `./verify_results/math/0.json`（裁判逐个判分）：

```json
[
  {
    "question": "一个长方形长 8 cm、宽 3 cm，求面积。",
    "answer": "24",
    "rollout": [
      {
        "sample_id": 0,
        "response": "<think>面积 = 长 × 宽 = 8 × 3</think><answer>24</answer>",
        "judge": "Analysis: 两者最终答案均为 24，结论一致。\nJUDGMENT: EQUIVALENT",
        "score": 0.0
      },
      {
        "sample_id": 1,
        "response": "<think>8 + 3 = 11</think><answer>11 cm²</answer>",
        "judge": "Analysis: 参考答案为 24，生成答案为 11，结论冲突。\nJUDGMENT: DIFFERENT",
        "score": 1.0
      }
    ]
  }
]
```

**④ 计算 Fail Rate**：该题 2 个 rollout 中 1 个 `score == 1.0`，

```
Fail Rate = 1 / 2 = 0.5
```

---

## 环境依赖

- Python 3.8+
- `vllm`、`transformers`、`tqdm`
- 多模态需要 `qwen_vl_utils`（提供 `process_vision_info`）
- 读取 Parquet 需要 `datasets` 或 `pandas`
- 集群执行依赖 Slurm（`srun`）与 Apptainer 容器镜像（脚本中为 `vllm-cu128.sif`）

```bash
pip install vllm transformers tqdm datasets qwen-vl-utils
```

> 注：Shell 脚本中的模型路径、分区名（`-p raise`）、容器镜像路径、
> 输入输出目录均为特定集群环境配置，迁移到其他环境时需相应修改。
> 若不使用 Slurm 集群，可直接调用 `python Rollout.py ...` /
> `python FailRateScorer.py ...` 单机运行。

---

## 性能参考（脚本注释）

- Qwen2.5VL-7B Rollout：1000 样本 × 5 rollouts ≈ 20 分钟；20k 样本 ≈ 400 分钟（4 卡）
- Qwen3-8B Thinking 裁判：1000 样本 ≈ 30 分钟；20k 样本 ≈ 1800 分钟（4 卡）
