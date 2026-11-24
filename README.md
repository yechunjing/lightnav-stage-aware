# stage_aware：阶段感知的指令—行为对齐（研究点二）

在 LightNav-0 上研究路线分岔处的指令—行为对齐。上游代码 `../LightNav-0/` 不修改，本目录只放我们自己的代码。

## 目录

```
sa/                    库代码
  paths.py             所有路径
  routes.py            R2R-CE 路线读取、分岔匹配（构建流程 ①、③ 的夹角筛选）
  fgr2r.py             FGR2R 前缀/后缀切分并映射回原文（构建流程 ②）
  lightnav_model.py    LightNav-0 输入构造、贪婪解码、teacher-forced 打分
scripts/
  build_pairs.py       生成指令级配对样本 → outputs/pairs/<split>.jsonl
  check_backends.py    HF 与 vLLM 两个后端的一致性检查
run_lightnav.sh        在 lightnav 推理环境中运行脚本（设好 PYTHONPATH 与 NVIDIA 库路径）
outputs/               生成物（不入 git）
```

## 环境

| 用途 | 解释器 |
|---|---|
| 数据处理（无外部依赖） | `/home/ubuntu/miniforge3/bin/python` |
| 模型推理 / 打分 | `./run_lightnav.sh <script>`（lightnav conda 环境，torch 2.10 / transformers 5.8 / vLLM 0.19.1） |
| Habitat 渲染 | `/home/ubuntu/miniforge3/envs/habitat/bin/python`（habitat-sim 0.3.1） |

## 已验证的结论

**配对数据（构建流程 ①–③）可复现**：`build_pairs.py` 得到的计数与报告表 2-7 完全一致。

| | train | val-unseen |
|---|---:|---:|
| 分岔路线对 | 5,180 | 1,025 |
| 转向分岔（θ ≥ 45°） | 2,695 | 669 |
| 可构造配对的路线对 | 2,445 | 651 |
| 指令级配对 | 18,876 | 5,403 |

其中 2,522 / 551 个样本的 S_B 是 B 的整条指令（B 的首条子指令就覆盖分支边），记为 `suffix_b_whole=true`，这类后缀会重复描述 B 自己的前段路线，分析时可单独统计。

**HF 前向必须显式传入 3D 位置编码**（`check_backends.py`，episode 664 的 94 个决策步）：

| 解码方式 | 与 vLLM 完全一致的步 |
|---|---:|
| LightNav 自带 HF `generate` | 10.6% |
| 本仓库 `greedy_tf`（显式 3D M-RoPE 位置） | 87.2% |

原因：transformers 5.8 的 Qwen3-VL 在缺少 `mm_token_type_ids` 时把视频 token 的位置退化为 1D 文本位置，
而 LightNav 的 HF 路径恰好丢掉了数据处理器给出的 `position_ids`。显式传入数据处理器用 `get_rope_index`
算出的 3D 位置（训练时所用）后，剩余 12 步差异全部是 bf16 下的并列或相差一个量化单位（0.0625/0.125），
teacher-forced argmax 与 vLLM 的逐 token 一致率为 95–100%。**训练与打分都必须走 `lightnav_model._forward_inputs`。**
