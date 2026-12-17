# stage_aware：阶段感知的反事实学习（研究点二）

GitHub 仓库：https://github.com/yechunjing/lightnav-stage-aware（私有）

在 LightNav-0（Qwen3-VL-4B）上研究 R2R-CE 路线分岔处的指令—行为对齐；
上游代码 `../LightNav-0/` 不修改，本目录只放我们自己的代码。

核心做法：在 R2R 路线上构造**反事实配对**
`(H, I_A, I_B, G_A, G_B, t_f)` —— 同一历史 H、同一分岔位置，两条共享前缀、后缀不同的指令 I_A / I_B，
各自对应沿分支 A / B 的专家参考动作 G_A / G_B。用 LoRA 微调（r=16、α=32，语言模型全部线性层，33M 参数，
视觉编码器冻结，1,200 步）。主方法 **v4a** 的损失为：

```
L = L_sft + L_branch + 0.2·L_shared + L_anchor + L_full
```

| 损失 | 作用位置 | 作用 |
|---|---|---|
| L_sft | 分岔窗口 [t_f, t_v] 随机一步（中性历史） | 行为克隆：I_A→G_A，I_B→G_B |
| L_branch | 同一步 | 间隔排序：要求两条指令的动作概率拉开（margin m=1） |
| L_shared | 共同阶段 T_s 一步 | 两条指令动作分布对称 KL一致（停止梯度），抑制后缀提前泄漏 |
| L_anchor | 共同阶段同一步 | KL(基座‖当前)，替代不可用的原始导航监督 |
| L_full | 完整路线随机一步（50% 取最后 15 步） | KL(基座‖当前)，保住终点停止行为 |

关键结果（V100 fp16 + 按位置约束解码，完整表见 `docs/PROGRESS.md` §11.5）：

| 指标 | 基座 | v4a seed 0 | v4a seed 1 |
|---|---:|---:|---:|
| 窗口诊断 0.75 m 双向正确 % | 54.2 | **66.5** | **66.3** |
| 闭环 配对可区分成功 %（567 个可区分分岔） | 42.3 | **48.0** | **49.7** |
| 完整 episode 200 子集 SR / SPL % | 66.5 / 60.6 | 71.5 / 62.3 | 67.5 / 59.7 |
| 完整 episode 500 子集 SR / SPL % | 64.4 / 59.8 | 69.4 / 61.2 | — |
| 完整 episode 全量 1,839 SR / SPL % | 68.41 / 62.86 | 评测中 | — |

消融链：仅 SFT（`abl_sft`）停止行为崩掉（SPL 33.6、步数 215）；加 L_full（`sft_full`）停止修回但 SPL 仍低 9.6、
闭环 43.2%；再加两项约束（v4a）绑定提升且 SPL 回到基座水平。每层缺一不可。

---

## 仓库结构

```
sa/                             核心库（12 个模块）
  paths.py                        所有路径（相对 stage_aware/.. 解析）
  routes.py                       读 R2R-CE 路线、找分岔、夹角筛选
  fgr2r.py                        FGR2R 子指令对齐 → 前缀/后缀切分回原文
  expert.py                       标定过的专家（纯追踪）、apos/opos 标签、自我坐标
  rvq.py                          RVQ 轨迹码本编解码（numpy）
  lightnav_model.py               LightNav-0 输入构造、贪婪解码、受限解码、打分
  lora.py                         LoRA 实现 + lora_disabled（向基座蒸馏）
  train_data.py                   ForkSet / FullRouteSet / DaggerSet
  habitat_utils.py                habitat 渲染、测地线（只在 habitat 环境导入）
  shard.py  wire.py               分片、policy_server 通信
scripts/                        45 个脚本
  build_pairs.py                  ①–③ 指令级反事实配对（纯 CPU）
  gen_forks.py  gen_neutral.py  gen_full.py   ④ 渲染历史帧与逐步标签（habitat）
  train.py                        阶段感知训练
  diagnose_window.py              开环窗口诊断
  closed_loop.py                  分岔闭环（原口径 / --to-goal）
  eval_r2r.py                     完整 episode 评测
  policy_server.py                模型端（评测用）
  window_summary.py / goal_compare.py / closed_loop_compare.py / r2r_summary.py / r2r_bootstrap.py  汇总与检验
  v100_*.sh                       流水线、排队、评测启动脚本
  mine_branches.py  render_branches.py  gen_suffix.py  vlm_probe.py  build_syn_pairs.py   合成数据实验（已放弃）
env/                            conda / pip 环境清单
docs/PROGRESS.md                研究进展详史（指标定义、全部结果、版本演进、运行手册）
run_lightnav.sh                 在 lightnav 环境运行脚本的包装
outputs/                        生成物（不进 git，见 .gitignore）
```

---

## 复现指南

### 1. 目录布局（必须保持）

`sa/paths.py` 用相对路径找数据：`WORKSPACE = stage_aware/..`，所有数据都在 `<ROOT>/LightNav-0/` 下。

```
<ROOT>/                                # 默认 ~/projects/lightnav
├── LightNav-0/                        # 上游代码与数据，不修改
│   ├── src/  habitat_server/
│   ├── checkpoints/LightNav-0/        # 基座权重 + action_tokenizer（9.1 GB）
│   └── data/
│       ├── datasets/R2R_VLNCE_v1-3_preprocessed/   # R2R-CE 数据（251 MB）
│       ├── datasets/FGR2R/                         # FGR2R 子指令标注（15 MB）
│       └── scene_datasets/mp3d/                    # MP3D *.glb + *.navmesh（6.0 GB）
└── stage_aware/                       # 本仓库（代码 + docs + outputs/）
```

### 2. 外部资源清单（不在 git 里）

| 路径 | 来源 | 大小 |
|---|---|---:|
| `LightNav-0/`（代码） | github.com/lightorigins/LightNav-0 | — |
| `LightNav-0/checkpoints/LightNav-0/` | Hugging Face `LightOriginsHQ/LightNav-0`（或 ModelScope 同名） | 9.1 GB |
| `LightNav-0/data/datasets/R2R_VLNCE_v1-3_preprocessed/` | R2R-CE 官方数据 | 251 MB |
| `LightNav-0/data/datasets/FGR2R/` | FGR2R 标注 `FGR2R_{train,val_seen,val_unseen}.json` | 15 MB |
| `LightNav-0/data/scene_datasets/mp3d/` | Matterport3D 场景，**只需 `*.glb` 与 `*.navmesh`**（MP3D 协议禁止公开再分发，只能按协议下载或机器间拷贝） | 6.0 GB |

**可选**：如果不想重跑 habitat 渲染，可以直接拷贝师兄/师姐的中间产物（都来自 R2R-CE **train** split）：

| 路径 | 用途 | 大小 |
|---|---|---:|
| `outputs/pairs/{train,val_unseen}.jsonl` | 指令级配对 | 114 MB |
| `outputs/forks/train_neutral/` | 训练用中性历史分岔样本 | 9.4 GB |
| `outputs/forks/train_full/` | L_full 用的完整路线历史 | 13 GB |
| `outputs/forks/val_unseen_neutral/` | 窗口诊断评测用 | 1.9 GB |
| `outputs/forks/val_unseen/` | 闭环评测用的沿 A 历史 | 1.5 GB |
| `outputs/train/v4a/`、`v4a_s1/` | 主方法 v4a 的 seed 0 / seed 1 权重（`lora_1200.pt` 各 253 MB）与训练日志；只要最终权重可只拷 `lora_1200.pt` + `args.json` + `log.jsonl` | 1.0 GB ×2 |
| `outputs/train/abl_sft/`、`sft_full/` | 消融“仅 SFT”“无约束 + 蒸馏”的权重与日志 | 1.0 GB ×2 |
| `outputs/v1_v3_weights/` | 第 1–3 版权重与当时的诊断/闭环结果 | 0.8 GB |
| `outputs/diag/`、`outputs/closed_loop/`、`outputs/r2r/` | 评测结果（对答案用） | ~0.2 GB |
| `outputs/audits/`、`outputs/checks/` | v4a SR 核查 CSV、fp16/fp32 一致性检查 | <5 MB |

注意：
- `outputs/` 被 `.gitignore` 排除，不进 git；不要上传到公开仓库。
- 有了 `outputs/pairs/` 和 `outputs/forks/` 后，训练和评测**不需要** `FGR2R`；只有重跑第 4 节从零构造配对时才要。
- `outputs/forks/train/`（沿 A 历史，6.6 GB）只在重跑 `gen_full.py` 时需要；`outputs/branches/`、`outputs/forks/train_syn*`、`outputs/dagger/` 是已放弃的负面结果，可不拷。

### 3. 环境

需要两个 conda 环境（清单在 `env/`）：

| 用途 | 环境 | 说明 |
|---|---|---|
| 推理 / 训练 / 窗口诊断 | `lightnav` | Python 3.11、torch 2.10、transformers 5.8、vLLM；`env/lightnav.yml`、`env/lightnav.pip.txt` |
| Habitat 渲染 / 闭环 / 完整 episode | `lightnav_habitat` | habitat-sim 0.3.1；`env/habitat.yml` / `env/habitat.explicit.txt` |

环境变量（模板见 `env/v100.env.example`，复制为 `~/projects/lightnav/v100.env` 后按自己的路径改）：

```bash
export SA_WS=$HOME/projects/lightnav
export LIGHTNAV_ENV=$HOME/anaconda3/envs/lightnav
export HABITAT_PY=$HOME/anaconda3/envs/lightnav_habitat/bin/python
export SA_DTYPE=fp16          # V100 没有 bf16 硬件；训练和评测都用 fp16
```

运行约定：

- 模型相关脚本一律 `./run_lightnav.sh <scripts/xxx.py> ...`（设置 PYTHONPATH 与 NVIDIA 库路径）
- habitat 相关脚本用 `$HABITAT_PY scripts/xxx.py ...`
- 数据构造前两步（`build_pairs.py`）纯 Python，任意环境即可
- **所有评测数字都来自 V100 fp16 + 按位置约束解码（`--constrained`）**；换精度/换卡请重测基座，不要混表
- V100 驱动没有 EGL 时，habitat 离屏渲染需要 `v100.env` 里的 `__EGL_VENDOR_LIBRARY_FILENAMES`（见 `scripts/setup_v100.sh`）；其他卡一般不需要

### 4. 从零构造数据（可选，可跳过）

若已有上表的 `outputs/` 中间产物，直接跳到第 5 节。

```bash
source ~/projects/lightnav/v100.env
cd ~/projects/lightnav/stage_aware

# ①–③ 指令级反事实配对（纯 CPU，秒级）
python scripts/build_pairs.py --split train
python scripts/build_pairs.py --split val_unseen

# ④ 渲染与标签（habitat 环境；train 共约 5 万帧，耗时较长，可用 --shard i/n 多卡）
$HABITAT_PY scripts/gen_forks.py   --split train          # 沿路线 A 的历史（闭环评测 / gen_full 需要）
$HABITAT_PY scripts/gen_forks.py   --split val_unseen
$HABITAT_PY scripts/gen_neutral.py --split train --all-steps          # 中性历史（训练用）
$HABITAT_PY scripts/gen_neutral.py --split val_unseen --all-steps     # 窗口诊断用
$HABITAT_PY scripts/gen_full.py    --split train          # 完整路线历史（L_full 用）
```

产物：`outputs/pairs/{split}.jsonl`、`outputs/forks/{split}/`（沿 A）、`outputs/forks/{split}_neutral/`（中性）、
`outputs/forks/train_full/`（完整路线）。统计见 `outputs/pairs/*_summary.json`：
train 3,813 个分岔 / 18,663 个配对；val-unseen 1,089 个分岔 / 5,391 个配对。

### 5. 训练 v4a

对应参数就是 `outputs/train/v4a/args.json` 的内容：

```bash
source ~/projects/lightnav/v100.env
cd ~/projects/lightnav/stage_aware
CUDA_VISIBLE_DEVICES=0 ./run_lightnav.sh scripts/train.py \
  --tag v4a --split train --variant _neutral --fork-step window \
  --g-tokens coarse --sft-tokens full \
  --w-sft 1 --w-branch 1 --w-shared 0.2 --w-anchor 1 --w-full-anchor 1 \
  --full-tail 15 --full-tail-prob 0.5 --margin 1 --delta 5 \
  --iters 1200 --accum 4 --lr 1e-4 --warmup 50 \
  --rank 16 --alpha 32 --dropout 0.05 --seed 0 --save-every 300
```

- 产物：`outputs/train/v4a/lora_1200.pt`（约 265 MB）和 `log.jsonl`
- 第二个 seed：同上命令，`--tag v4a_s1 --seed 1`（论文里 v4a 用 seed 0/1 两次验证）
- 耗时约 9 小时 / 单张 V100，显存约 10–12 GB（长 t_f 样本被 `--max-tf 120` 跳过）
- `scripts/v100_run.sh <GPU> <TAG> <PORT> --w-full-anchor 1` 是"训练 → 完整 episode → 窗口诊断 → 分岔闭环"一条龙包装（`scripts/v100_job.sh` 是排队版）

### 6. 评测

**6.1 开环窗口诊断（决策层）**

```bash
./run_lightnav.sh scripts/diagnose_window.py --sample 800 --tag base_v100 --constrained
./run_lightnav.sh scripts/diagnose_window.py --sample 800 --tag v4a --constrained \
    --lora outputs/train/v4a/lora_1200.pt
python scripts/window_summary.py outputs/diag/window_base_v100.jsonl outputs/diag/window_v4a.jsonl
```

在分岔前 ≈1.2 / 0.75 / 0.3 m 三个位置做单步贪婪解码，报双向正确率 / 两条指令走同一分支比例。

**6.2 分岔闭环（`--to-goal`，主指标）**

```bash
./run_lightnav.sh scripts/policy_server.py --port 6500 --constrained \
    --lora outputs/train/v4a/lora_1200.pt &
$HABITAT_PY scripts/closed_loop.py --split val_unseen --policy server --port 6500 \
    --tag v4a --to-goal --shard 0/2
$HABITAT_PY scripts/closed_loop.py --split val_unseen --policy server --port 6500 \
    --tag v4a --to-goal --shard 1/2
python scripts/goal_compare.py base_v100 v4a      # 567 个可区分分岔上的配对可区分成功
```

从 t_f−5 步出发、最多 200 步；停止时到本指令终点测地线距离 < 3 m 且离另一终点 ≥ 3 m 为可区分成功。
基座同样流程，`--tag base_v100`（不带 `--lora`）。专家自检：`--policy expert`。

**6.3 完整 episode（通用导航）**

```bash
./run_lightnav.sh scripts/policy_server.py --port 6500 --constrained \
    --lora outputs/train/v4a/lora_1200.pt &
$HABITAT_PY scripts/eval_r2r.py --policy server --port 6500 --tag r2r_v4a_full \
    --sample 0 --shard 0/3          # 全量 val_unseen 1,839 个（与 LightNav-0 论文口径一致）
# 也可 --sample 500 --seed 0（旧口径子集）；多卡时 shard 0/3,1/3,2/3 各用一张卡
python scripts/r2r_summary.py r2r_base_full r2r_v4a_full     # 自动合并 shard，成对检验
```

- 基座：同样命令不带 `--lora`，`--tag r2r_base_full`
- 可用 `scripts/v100_eval_r2r_full.sh <GPU> <TAG> <端口> <shard i/n> [lora.pt]` 一键起一个 shard
- 置信区间脚本：`scripts/r2r_bootstrap.py`
- 注意：成功判定 = 结束时到目标测地线距离 < 3 m，至多 500 步，动力学与 habitat-lab VLN-CE 一致

### 7. 对答案（v4a seed 0 / seed 1 vs 基座）

见本文开头的表；各配置完整表与 z 值见 `docs/PROGRESS.md` §11.5。

### 8. 常见注意事项

- `LightNav-0/` 上游代码不要修改；我们的改动全在 `stage_aware/`
- 评测一律 `--constrained`；训练/评测统一 fp16，不要混用 bf16 的数字比较
- `outputs/`、`logs/`、模型权重、数据都不进 git（`.gitignore` 已排除 `outputs/`）
- 训练只用 R2R-CE **train** split（场景与 val_unseen 完全不重叠）；val_unseen 只用于评测与诊断
- 合成反事实数据（`train_syn`）与反事实 DAgger（`dagger`）是已放弃的负面结果，复现主结果不需要
- 指标定义与术语（t_f、t_v、共同阶段 T_s、配对可区分成功等）见 `docs/PROGRESS.md` §4 与 §11

---

## 文档

- `docs/PROGRESS.md` —— 研究进展详史：指标定义、开发过程、全部实验数字、版本演进、V100 运行手册
