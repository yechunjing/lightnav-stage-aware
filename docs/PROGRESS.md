# LightNav 研究点二：阶段感知反事实学习 —— 研究进展与运行说明

截至 2026-11-27 20:30。本文件同时是项目交接说明：新的会话（或其他人）只读这一份即可接手。
代码仓库：`stage_aware/`（本机 git；GitHub 私有仓库 `haonan-ai/zhongqi` 的 `stage_aware` 分支；V100 上 `~/projects/lightnav/stage_aware`）。
更细的验证记录见 `stage_aware/README.md`。

---

## 0. 一句话现状

在 LightNav-0（Qwen3-VL-4B）上，用 R2R-CE 分岔路线构造的反事实指令对做 LoRA 训练。第 3 版把闭环双向分岔成功率（CFS）
从基座的 43.2% 提到 56.7%（651 个分岔，McNemar z = 6.38），并且模型真正开始按指令选分支（已进入分支中走对 81.7% → 87.7%，
两条指令走同一分支 25.2% → 17.8%）。遗留问题：约 1% 的输出格式错误（已用按位置约束解码处理，复评中）、过早偏离（PDR）略高于基座。
主线实验已迁到研究所的 3 × V100，正在并行跑 λ₁ 敏感性与消融。

---

## 1. 研究问题与方法

**问题**：VLN 指令通常是“前缀（共同路段）+ 后缀（分岔后的走法）”。在路线分岔处，模型应依据后缀选分支（指令—行为绑定），
而在到达分岔之前，不应被尚未生效的后缀影响（共同阶段一致）。

**基座**：LightNav-0。每个决策步输出 5 个 token：`<apos_*>`（可行点，48×27 网格 1–1296；1297/1298 原地左/右转，1299 停止）、
`<opos_*>`（目标点，0 = 不可见）、`<act_l0/l1/l2_*>`（3 级 RVQ 轨迹码，解码为 10 个航点，横向 0.15 m/步）。
Habitat 闭环只执行第一个非零航点（速度控制，≤0.25 m、≤30°/步）。SlowFast 全历史视频输入。

**反事实样本** (H, I_A, I_B, G_A, G_B, t_f)：两条参考路线共享前缀后在节点 v 分开；用 FGR2R 子指令把 A 的指令切成前缀 P + 后缀 S_A，
B 的后缀为 S_B，I_B = P + S_B。沿 A（或“中性”地直行到 v）渲染导航历史 H；每步用标定过的专家沿两条分支前推 10 步，
编码成 G_A、G_B（可行点标签 + 3 个轨迹码）；t_f = 两条参考轨迹任一航点相距 > 0.5 m 的最早决策步（中位在 v 之前 8 步 ≈ 1.2 m）。

**训练（LoRA，r = 16，α = 32，作用于语言模型的全部线性层，33M 参数；视觉编码器冻结）**，每个样本：
- 分岔监督步 t_w（第 1 版只在 t_f；第 2 版起在 [t_f, t_v] 内均匀取一步，用中性历史）：
  - `L_sft`：两条指令各自正确动作的交叉熵（第 3 版起覆盖可行点邻域 + l0 + l1 + l2）；
  - `L_branch = softplus(m − Δ_A) + softplus(m − Δ_B)`，Δ 为 G 的长度归一化 log p 差，粗粒度 G = [log P(可行点 ∈ 标签 3×3 邻域), log p(l0)]，m = 1；
- 共同阶段步 t_s ∈ T_s = {t < min(t_f − Δ, t_same)}（Δ = 5；t_same 为两条分支参考动作首次不同的步）：
  - `L_shared`：两条指令下可行点 / l0 / l1 / l2 位置分布的对称 KL（停止梯度），权重 λ₁；
  - `L_anchor`：LoRA 关闭时的基座分布 → 当前分布的 KL（I_A 下 5 个位置），权重 1。
    **这替代了报告里的“原始导航监督”**：LightNav-0 未公开训练数据，直接用专家标签做全程 SFT 会改变模型自身的细粒度偏好。
- 1200 次迭代 × 4 个样本，lr 1e-4（50 步预热 + 余弦），梯度裁剪 1.0，梯度检查点。

---

## 2. 数据规模

| | train | val-unseen |
|---|---:|---:|
| 指令级配对（与报告表 2-7 一致） | 18,876 | 5,403 |
| 有向分岔（有可用 t_f） | 3,813 | 1,089 |
| 覆盖的配对 | 18,663 | 5,391 |
| 沿 A 渲染的帧 | 52,932 | 11,568 |
| t_f 中位数（决策步） | 29 | 35 |

另有中性历史（直行到 v）：`outputs/forks/{train,val_unseen}_neutral`。所有样本在本机与 V100 上独立生成，统计完全一致。

---

## 3. 已验证的基础设施

| 检查 | 结论 |
|---|---|
| HF 打分 vs vLLM | transformers 5.8 下必须显式传 3D M-RoPE 位置；否则与 vLLM 完全一致的步只有 10.6%，传入后 87.2%（逐 token 95–100%，余下为 bf16 并列） |
| 渲染 | habitat_sim 直接渲染与评测录像 PSNR 38 dB（录像 JPEG 本身 36.5 dB）；V100 与本机逐像素一致（138 dB） |
| 专家轨迹 | 与模型实际航点 ADE 中位 5.6 cm（0.15 m/步，行进中 ≤20°/步，偏差 > 60° 原地 30°/步，纯追踪前视 0.6 m） |
| 可行点标签 | 取前方 2.8 m 内最远的可见路线点（深度判遮挡），与模型 ±1 格一致 76.6%（不判遮挡 60.6%） |
| KV 缓存打分 | 与整段前向误差 ≤ 0.14（bf16 噪声内），贪婪解码完全相同 |
| 闭环框架 | 动力学复现 habitat-lab VelocityAction；专家自检 CFS 100%、PDR 0% |
| V100 fp16 | 无溢出（最大激活为 fp16 上限的 24%）；与 fp32 相比贪婪输出 98.5% 相同、分支判断 100% 相同（本机 bf16 与 fp32：91.5% / 99%） |

---

## 4. 指标定义（与中期报告原文不同之处，写论文时必须改）

1. **共同阶段 T_s** 额外要求两条分支的参考动作相同（可行点看前方 2.8 m，中位在 t_f 前 9 步就已不同）。
2. **Same seq.（5 个 token 完全相同）** 在 LightNav 的细粒度输出上几乎恒为 0–5%，没有信息量；改报“贪婪解码分支判断”
   （解码轨迹离哪条参考轨迹更近）：**双向正确率**、**两条指令走同一分支的比例**。
3. **Both+** 的精确 token 口径主要反映标签拟合；粗粒度口径（可行点邻域 + l0）与贪婪分支判断一致率 83.7%（精确口径 74.5%）。
   训练后两者都提升而分支选择可能不变，所以**以行为指标（贪婪分支判断、闭环）为主**。
4. **闭环进入分支**：原定义“到达分支下一节点 1 m 内”在下一节点离 v 很近时失效（专家只有 54.5%）。改为几何判定：
   离 v ≥ min(1.5 m, 0.8 × 分支长度)、离开共同路段（或已到达 v）后，离某分支 1 m 内且比另一分支和共同路段都近；
   执行结束时离 v ≥ 0.5 m 且明显更靠近某分支则按最近分支计。CFS = 两次执行都进入对应分支；PDR = 到 v（1 m 内）之前偏离共同路段 > 1 m。
   测试从路线 A 第 t_f − 5 步的位姿开始，至多 60 步。
5. **按位置约束解码**（`--constrained`）：5 个位置各自只允许对应类别的 token。LightNav 默认只限制在“全部动作 token 的并集”。
   对基座、第 1、2 版是空操作（已验证 1,200/1,200 输出逐 token 相同），对第 3 版消除格式错误。**今后所有评测统一使用。**
6. **窗口诊断**：中性历史上，离 v 约 1.2 m（≈ t_f）、0.75 m、0.3 m 三处的绑定（800 对）。

---

## 5. 实验结果

### 5.1 基座诊断（val-unseen 全部 5,391 对，t_f 处，沿 A 的历史）

| 指标 | 完整指令 | 仅后缀 |
|---|---:|---:|
| 贪婪解码双向正确 | 50.4% | 52.9% |
| 两条指令走同一分支 | 46.8% | 42.9% |
| Both+（粗粒度 / 精确） | 50.4% / 31.7% | 48.3% / 33.6% |

- 绑定明显不足（约一半配对不看指令）。中期报告的预估（Both+ 76.4%）偏乐观。
- **仅后缀输入基本没有帮助**：报告中“瓶颈在进度定位”的判断不被支持，难点在后缀理解本身。
- 按后缀方向词分组（窗口诊断，基座，双向正确）：两条后缀方向相反（一条 left 一条 right，90 对）61–67%；只有一条含方向词（432 对）49–56%；
  都不含方向词、只靠地标（278 对）38–50%。
- 分岔前对称 KL 0.63（可行点 1.46，轨迹 token 0.36），远高于报告预估的 0.08。

### 5.2 版本演进（本机 5060 Ti，bf16）

| 版本（tag） | 相对上一版的改动 | 动机 |
|---|---|---|
| 第 1 版 `full_coarse` | 分岔监督只在 t_f，沿 A 的历史 | 初版 |
| 第 2 版 `window_coarse` | 分岔监督改为 [t_f, t_v] 内随机一步，中性历史 | 第 1 版只在 t_f 变好，越靠近 v 越差 |
| 第 3 版 `window_sftfull` | 窗口内 SFT 也覆盖 l1、l2（`--sft-tokens full`） | 第 2 版提前偏离：离 v 0.75 m 处首步转角中位 3.6°（标签 0.2°），而 l1/l2 无监督 |

### 5.3 闭环（val-unseen 651 个分岔，每个分岔一组指令对；并集白名单解码）

| 指标 | 基座 | 第 1 版 | 第 2 版 | 第 3 版 |
|---|---:|---:|---:|---:|
| **CFS** | 43.2 | 50.4 | 56.2 | **56.7** |
| 单次进入正确分支 | 66.4 | 72.6 | 75.4 | 75.0 |
| **已进入分支中走对** | 81.7 | 78.9 | 84.9 | **87.7** |
| **两条指令走同一分支** | 25.2 | 32.4 | 22.4 | **17.8** |
| 分岔口停住 | 17.0 | 3.8 | 3.5 | 11.4 |
| PDR | 3.0 | 3.0 | 7.9 | 4.2 |
| CFS vs 基座（变好 / 变差，z） | — | 124 / 77，3.32 | 150 / 65，5.80 | 139 / 51，6.38 |

（单位 %）**第 3 版 + 约束解码（本机 bf16，651 个分岔）**：CFS 58.7（vs 基座 152 / 51，z = 7.09）、已进入分支中走对 87.3、两条指令走同一分支 19.2、停住 6.2、PDR 4.8。约束解码把格式错误从 0.95% 降为 0；剩余 81 次停住中 69 次是模型主动输出停止码（l0 = 6），其中 16 次已在终点 1 m 内。

### 5.4 窗口诊断（中性历史，800 对；贪婪双向正确 % / 两条指令走同一分支 %，完整指令）

| 离 v | 基座 | 第 1 版 | 第 2 版 | 第 3 版 | 第 3 版（约束解码） |
|---|---|---|---|---|---|
| ≈1.2 m（t_f） | 46.8 / 49.6 | 56.4 / 42.0 | 54.7 / 43.7 | 54.8 / 43.6 | 54.9 / 43.4 |
| ≈0.75 m | 55.0 / 42.9 | 43.3 / 55.1 | 60.4 / 37.1 | 65.9 / 31.5 | 66.3 / 31.3 |
| ≈0.3 m | 51.9 / 45.9 | 41.5 / 56.4 | 62.2 / 35.7 | 66.7 / 32.2 | 66.7 / 32.3 |

首步转角中位（离 v ≈0.75 m，正确值 ≈0°）：基座 1.0°、第 1 版 0.1°、第 2 版 3.6°、第 3 版 3.8°。

### 5.5 主要发现

1. 第 1 版：偏好打分提升（Both+ 粗粒度 48.5 → 66.2），但实际分支选择不变；CFS 提升全部来自“不再在分岔口停住”（17% → 4%）。
2. 只监督 t_f 会让模型在 t_f 之后退化；监督整个分岔窗口（第 2 版）后，靠近 v 处的绑定比基座高约 10 个点，闭环开始真正按指令选分支。
3. 第 2 版的代价是 PDR 升到 7.9%：偏离多发生在 t_f 后约 3 步（离 v 约 1.8 m），标签本身无问题，是模型学会了往哪边转却没学会何时转。
4. 第 3 版（监督 l1/l2）PDR 回落到 4.2%、绑定最好，但约 1% 的步把 `act_l2` 放到 `act_l0` 的位置（解码失败 → 零速度 → 被当作停止），
   导致“停住”回升到 11.4%；按位置约束解码可消除这类错误。但离 v 0.75 m 处首步转角并未减小，PDR 下降的原因仍需细看。

---

## 6. 正在进行的工作（2026-11-27 下午）

**V100（3 张卡并行，fp16，评测用约束解码；`scripts/v100_run.sh`：训练 → 窗口诊断 → 闭环）**，14:28 启动：

| GPU | tag | 相对第 3 版 | 目的 |
|---|---|---|---|
| 0 | `v3_l05` | λ₁ = 0.5 | λ₁ 敏感性（报告图 2-9），压低 PDR |
| 1 | `v3_l10` | λ₁ = 1.0 | 同上 |
| 2 | `abl_sft` | 去掉 L_branch 与 L_shared | 消融：提升来自数据还是来自损失 |

进度：`tail ~/projects/lightnav/logs/run_<tag>.log`；训练曲线 `stage_aware/outputs/train/<tag>/log.jsonl`；
结果 `stage_aware/outputs/diag/window_<tag>.jsonl`、`stage_aware/outputs/closed_loop/val_unseen_<tag>.jsonl`。
实测（无他人占用时）：`v3_l05` / `v3_l10` 每次迭代约 22–23 秒（本机 5060 Ti 同配置 16.8 秒），训练约 22:00 结束，评测完约次日凌晨 2–3 点；`abl_sft` 少了偏好与一致性的前向，约 10.5 秒/迭代，训练约 18:00 结束，评测完约 23:00。

**本机 5060 Ti**：已不再跑实验（第 3 版约束解码复评 19:43 完成）。

**V100 自动排队**（`scripts/v100_queue.sh`，队列文件 `~/projects/lightnav/queue.txt`，可随时追加；日志 `logs/queue.log`）：
哪张卡上本账号没有任务且剩余显存 ≥ 14 GB，就启动下一项。当前队列：`base_v100`、`v3_v100`（分岔评测）→ `r2r_base`、`r2r_v3`（完整 episode，500 个）→ `v2_v100`、`v1_v100`。每项分岔评测单卡约 4 小时，完整 episode 评测约 8–11 小时。
本机第 1–3 版的最终 LoRA 权重与全部结果已复制到 V100：`stage_aware/outputs/from_5060/`。

---

## 7. 下一步

1. V100 三组结束后：`python scripts/closed_loop_compare.py base ...` 对比；λ₁ = 0.2 / 0.5 / 1.0 画敏感性曲线；
   消融链：仅 SFT（`abl_sft`）→ + 分岔偏好 → + 共同阶段一致性（第 3 版）。
2. **最终对比表统一在 V100 上评测**（fp16 + 约束解码）：基座与 `from_5060` 里的第 1–3 版权重重新跑窗口诊断和闭环
   （`scripts/multi_gpu.sh closed_loop <tag> <lora>`，三卡分片）。若要求 λ₁ 曲线严格同条件，在 V100 上重训 λ₁ = 0.2。
3. **通用导航能力**：`scripts/eval_r2r.py`（SR / SPL / NE / OS / nDTW，与 habitat-lab 定义一致；专家自检 SR 100%）已排入队列，基座与第 3 版各 500 个随机 episode；`python scripts/r2r_summary.py r2r_base r2r_v3` 成对比较。
4. 分析第 3 版剩余的“停住”（是否为真实的停止码）与 PDR 的来源；考虑把共同阶段约束延伸到窗口前段。
5. 更新中期报告：2.2.2（T_s 定义）、2.2.3（指标定义、真实诊断数值、“进度定位”结论）、方法（L_anchor 替代原始监督）、表 2-8 / 2-10 / 图 2-9。

---

## 8. V100 运行手册

**访问方式**：V100（172.18.32.8）不能直接在本机开 Claude 会话（Anthropic 接口对该网络返回 403）。
目前由 5060 Ti 主机上的会话经用户 Mac 的反向隧道控制：Mac 上运行
`caffeinate -i ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -R 2222:172.18.32.8:22 ubuntu@10.1.100.185`，
5060 Ti 上 `ssh v100` 即可（专用密钥，备注 `stage_aware@5060ti->v100`）。V100 上的任务都用 nohup/setsid 运行，隧道断开不影响。

**目录**
```
~/projects/lightnav/
├── LightNav-0/          上游代码（src、habitat_server）+ checkpoints/LightNav-0（ModelScope 下载，SHA-256 与 HF 一致）+ data/
├── stage_aware/         本仓库（git checkout，远程为 ../stage_aware.git）
├── stage_aware.git/     裸仓库：5060 Ti 上 `git push v100 master`，V100 上 `git pull`
├── nvidia_egl/          用户目录里的 NVIDIA EGL 库（见下）
├── v100.env             运行任何脚本前先 source
└── logs/
```

**环境**：`source ~/projects/lightnav/v100.env` 设置
`LIGHTNAV_ENV=~/anaconda3/envs/lightnav`（Python 3.11，torch 2.10.0+cu126，transformers 5.8.0，git）、
`HABITAT_PY=~/anaconda3/envs/lightnav_habitat/bin/python`（与本机逐包相同）、`SA_DTYPE=fp16`、EGL 变量。
git 在 `~/anaconda3/envs/lightnav/bin/git`（系统没有 git，无 sudo）。

**常用命令**（在 `~/projects/lightnav/stage_aware` 下，先 source v100.env）
```bash
# 一张卡的完整实验（训练 → 窗口诊断 → 闭环），额外参数覆盖第 3 版的设置
nohup setsid bash scripts/v100_run.sh <GPU> <tag> <端口> --w-shared 0.5 > /dev/null 2>&1 &
# 三卡分片评测一个已训练模型（窗口诊断 / 闭环 / t_f 诊断）
GPUS="0 1 2" bash scripts/multi_gpu.sh window <tag> outputs/train/<tag>/lora_1200.pt
GPUS="0 1 2" bash scripts/multi_gpu.sh closed_loop <tag> outputs/train/<tag>/lora_1200.pt
# 汇总
$LIGHTNAV_ENV/bin/python scripts/closed_loop_compare.py base <tag1> <tag2>
$LIGHTNAV_ENV/bin/python scripts/window_summary.py outputs/diag/window_base.jsonl outputs/diag/window_<tag>.jsonl
```
（`multi_gpu.sh` 与 `diagnose*.py` / `policy_server.py` 需要加 `--constrained` 时，直接调用脚本并传入该参数；`v100_run.sh` 已默认使用。）

**注意事项**
- V100 能访问 PyPI、清华镜像、PyTorch 官方源、conda-forge、aihabitat、ModelScope；**不能访问 GitHub、Hugging Face、pypi.nvidia.com**。
  torch 的 cu126 索引把 nvidia-* 依赖指向 pypi.nvidia.com：先 `--no-deps` 装 torch，再从清华镜像补依赖。
- 系统驱动 550.54.15（.run 安装）**没有 NVIDIA EGL**，habitat-sim 无法离屏渲染：已把同版本 `libnvidia-gl-550-server` 解压到 `nvidia_egl/`，
  由 v100.env 里的 `__EGL_VENDOR_LIBRARY_FILENAMES` 与 `LD_LIBRARY_PATH` 启用。habitat 日志里的 “SSD Load Failure” 是缺少语义文件（未传），无害。
- conda 22.9 的依赖解析器在 conda-forge 上会卡死：habitat 环境用 `env/habitat.explicit.txt` 精确清单安装。
- **fp16**：训练启用动态损失缩放，开头几步出现 `grad_norm=nan` 并减半 loss scale 属正常；留意被跳过的步比例。V100 上的 bf16 是软件模拟，约慢 50 倍，不要用。
- 单张 V100 训练比 5060 Ti 慢约 30%（22–23 vs 16.8 秒/迭代；V100 无 FlashAttention），诊断与闭环推理快约 1.8 倍；优势在三卡并行与 32 GB 显存。
- **显卡多人共用**（kangqiming、lifan 等）。启动前看 `nvidia-smi`；他人占用时速度会明显下降。
- 评测一律用 `--constrained`；不同硬件 / 精度的结果不要混在同一张表里。

---

## 9. 文件索引（`stage_aware/`）

| 文件 | 作用 |
|---|---|
| `sa/lightnav_model.py` | 输入构造、3D 位置打分、KV 缓存打分与贪婪解码、精度切换（SA_DTYPE）、按位置约束白名单 |
| `sa/expert.py`、`sa/rvq.py`、`sa/habitat_utils.py` | 专家与标签、RVQ 编解码、渲染与测地线 |
| `sa/lora.py`、`sa/train_data.py` | LoRA（不依赖 peft）、训练采样 |
| `scripts/build_pairs.py` → `gen_forks.py` / `gen_neutral.py` | 配对 → 沿 A 历史 / 中性历史与逐步标签 |
| `scripts/train.py` | 训练（`--fork-step`、`--variant`、`--g-tokens`、`--sft-tokens`、各损失权重） |
| `scripts/diagnose.py`、`diagnose_window.py` | t_f 处诊断、分岔窗口诊断 |
| `scripts/policy_server.py` + `closed_loop.py` | 闭环测试（模型端 / Habitat 端） |
| `scripts/diag_summary.py`、`window_summary.py`、`closed_loop_compare.py` | 汇总 |
| `scripts/v100_run.sh`、`multi_gpu.sh`、`setup_v100.sh` | V100 实验流水线、多卡分片、环境搭建 |
| `scripts/fig_progress.py` | 进展总览图 |
