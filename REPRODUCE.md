# REPRODUCE.md — 研究点二「阶段感知的反事实学习」复现指南

> 面向想复现或参考这个工作的同学。方法、指标定义、全部结果与版本演进见
> [`docs/paper_draft.md`](docs/paper_draft.md) 和 [`docs/PROGRESS.md`](docs/PROGRESS.md)。
> 本文件只讲：要准备什么、按什么顺序跑、怎么对答案。

## 0. 一句话说明

基座是 LightNav-0（Qwen3-VL-4B），数据集是 R2R-CE val-unseen。
我们在 R2R 路线的分岔处构造反事实配对 (H, I_A, I_B, G_A, G_B, t_f)，用 LoRA 微调；
主方法记为 **v4a**，损失为
`L = L_sft + L_branch + 0.2·L_shared + L_anchor + L_full`（见 `scripts/train.py` 与 `docs/paper_draft.md` §2）。
训练 1,200 步，LoRA r=16、α=32（语言模型全部线性层，33M 参数，视觉编码器冻结）。

## 1. 目录布局（必须保持）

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

## 2. 外部资源清单（不在 git 里）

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
| `outputs/train/v4a/` | v4a 权重（`lora_1200.pt` 265 MB）与训练日志 | 1.0 GB |
| `outputs/diag/`、`outputs/closed_loop/`、`outputs/r2r/` | 评测结果（对答案用） | ~0.2 GB |

注意：`outputs/` 被 `.gitignore` 排除，不进 git；不要上传到公开仓库。

## 3. 环境

需要两个 conda 环境（清单在 `env/`）：

| 用途 | 环境 | 说明 |
|---|---|---|
| 推理 / 训练 / 窗口诊断 | `lightnav` | Python 3.11、torch 2.10、transformers 5.8、vLLM；`env/lightnav.yml`、`env/lightnav.pip.txt` |
| Habitat 渲染 / 闭环 / 完整 episode | `lightnav_habitat` | habitat-sim 0.3.1；`env/habitat.yml` / `env/habitat.explicit.txt` |

环境变量（照 `v100.env` 设置，按自己的路径改）：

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

## 4. 从零构造数据（可选，可跳过）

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

## 5. 训练 v4a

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

## 6. 评测

### 6.1 开环窗口诊断（决策层）

```bash
./run_lightnav.sh scripts/diagnose_window.py --sample 800 --tag base_v100 --constrained
./run_lightnav.sh scripts/diagnose_window.py --sample 800 --tag v4a --constrained \
    --lora outputs/train/v4a/lora_1200.pt
python scripts/window_summary.py outputs/diag/window_base_v100.jsonl outputs/diag/window_v4a.jsonl
```

在分岔前 ≈1.2 / 0.75 / 0.3 m 三个位置做单步贪婪解码，报双向正确率 / 两条指令走同一分支比例。

### 6.2 分岔闭环（`--to-goal`，主指标）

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

### 6.3 完整 episode（通用导航）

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

## 7. 对答案（v4a seed 0 / seed 1 vs 基座）

| 指标 | 基座 | v4a seed 0 | v4a seed 1 |
|---|---:|---:|---:|
| 窗口诊断 0.75 m 双向正确 % | 54.2 | **66.5** | **66.3** |
| 闭环 配对可区分成功 %（567 个可区分分岔） | 42.3 | **48.0** | **49.7** |
| 完整 episode 200 子集 SR / SPL % | 66.5 / 60.6 | 71.5 / 62.3 | 67.5 / 59.7 |
| 完整 episode 500 子集 SR / SPL % | 64.4 / 59.8 | 69.4 / 61.2 | — |
| 完整 episode 全量 1,839 SR / SPL % | 68.41 / 62.86 | 评测中 | — |

消融对照：仅 SFT（`abl_sft`，L_sft + L_anchor）完整 episode SPL 33.6、步数 215；
无约束+蒸馏（`sft_full`）SPL 51.0、闭环 43.2%。各配置的完整表与 z 值见 `docs/paper_draft.md` §4。

## 8. 常见注意事项

- `LightNav-0/` 上游代码不要修改；我们的改动全在 `stage_aware/`
- 评测一律 `--constrained`；训练/评测统一 fp16，不要混用 bf16 的数字比较
- `outputs/`、`logs/`、模型权重、数据都不进 git（`.gitignore` 已排除 `outputs/`）
- 训练只用 R2R-CE **train** split（场景与 val_unseen 完全不重叠）；val_unseen 只用于评测与诊断
- 合成反事实数据（`train_syn`）与反事实 DAgger（`dagger`）是已放弃的负面结果，复现主结果不需要
- 有疑问先看 `docs/PROGRESS.md` §11（版本演进、各配置对比、术语）与 §4（指标定义）
