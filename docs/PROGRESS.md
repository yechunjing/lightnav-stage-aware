# LightNav 研究点二：阶段感知反事实学习 —— 研究进展与交接说明

截至 **2026-11-28 21:45**。本文件是项目的唯一交接文档：接手的人（或新的 Claude 会话）读完这一份即可继续工作。
更细的早期验证记录见 `stage_aware/README.md`。

- 项目目录（V100）：`~/projects/lightnav/`；代码仓库 `~/projects/lightnav/stage_aware/`（git）。
- 从 2026-11-28 起，工作改为**直接在 V100 上的 Claude 会话**中进行；此前由公司 5060 Ti 主机上的会话经用户 Mac 的反向隧道远程操作。
  两边不要同时改代码或启动任务。

---

## 0. 现状一览

| 项 | 状态 |
|---|---|
| 反事实数据 | 完成：train 3,813 个分岔 / 18,663 对，val-unseen 1,089 个分岔 / 5,391 对；另有中性历史与完整路线历史 |
| 最好的分岔结果 | 第 3 版：闭环 CFS 43.9% → **58.1%**（V100 统一评测，651 个分岔，z = 6.61） |
| 主要问题 | 第 3 版**损害通用导航**：完整 episode 中不会适时停止（SPL 50.4 → 40.6，平均步数翻倍） |
| 消融结论 | 分岔处大部分提升来自反事实数据本身（仅 SFT：CFS 55.9%）；两项约束的增益主要在离分岔 0.75 m 处的绑定、PDR 与“两条指令走同一分支” |
| **正在运行** | 第 4 版（修复停止行为）：v4a 训练中，v4b 排队；第 1、2 版的 V100 分岔重评收尾中（见 §6） |

---

## 1. 研究问题与方法

**问题**：VLN 指令通常是“前缀（共同路段）+ 后缀（分岔后的走法）”。在路线分岔处，模型应依据后缀选分支（指令—行为绑定）；
在到达分岔之前，不应被尚未生效的后缀影响（共同阶段一致）。

**基座 LightNav-0**（Qwen3-VL-4B）。每个决策步输出 5 个 token：`<apos_*>`（可行点，48×27 网格 1–1296；1297/1298 原地左/右转，1299 停止）、
`<opos_*>`（目标点，0 = 不可见）、`<act_l0/l1/l2_*>`（3 级 RVQ 轨迹码，解码为 10 个航点；停止码为 (6, 122, 174)）。
Habitat 闭环只执行第一个非零航点（速度控制，≤0.25 m、≤30°/步）。输入为 SlowFast 全历史视频。

**反事实样本** (H, I_A, I_B, G_A, G_B, t_f)：两条参考路线共享前缀后在节点 v 分开；用 FGR2R 子指令把 A 的指令切成前缀 P + 后缀 S_A，
B 的后缀为 S_B，I_B = P + S_B。渲染导航历史 H（沿 A，或“中性”地直行到 v）；每步用标定过的专家沿两条分支各前推 10 步，
编码成 G_A、G_B（可行点标签 + 3 个轨迹码）；t_f = 两条参考轨迹任一航点相距 > 0.5 m 的最早决策步（中位在 v 前 8 步 ≈ 1.2 m）。

**训练**：LoRA（r = 16，α = 32，语言模型全部线性层，33M 参数；视觉编码器冻结），1200 次迭代 × 4 个样本，lr 1e-4（50 步预热 + 余弦）。
每个样本：
- 分岔监督步 t_w（第 2 版起在 [t_f, t_v] 内均匀取一步，中性历史）：
  - `L_sft`：两条指令各自正确动作的交叉熵（第 3 版起覆盖可行点 3×3 邻域 + l0 + l1 + l2）；
  - `L_branch = softplus(m − Δ_A) + softplus(m − Δ_B)`，Δ 为粗粒度 G = [log P(可行点 ∈ 标签邻域), log p(l0)] 的长度归一化 log p 差，m = 1；
- 共同阶段步 t_s ∈ T_s = {t < min(t_f − 5, t_same)}（t_same：两条分支参考动作首次不同的步）：
  - `L_shared`：两条指令下可行点 / l0 / l1 / l2 分布的对称 KL（停止梯度），权重 λ₁ = 0.2；
  - `L_anchor`：LoRA 关闭时的基座分布 → 当前分布的 KL，权重 1。**它替代了报告里的“原始导航监督”**（LightNav-0 未公开训练数据）；
- 第 4 版新增 `L_full_anchor`：在 train 路线**完整历史**（起点 → 终点 → 停止）的随机步上向基座蒸馏，50% 的样本取自最后 15 步。

---

## 2. 数据（`stage_aware/outputs/`）

| 数据 | 位置 | 规模 |
|---|---|---|
| 指令级配对 | `pairs/{train,val_unseen}.jsonl` | 18,876 / 5,403（与报告表 2-7 一致） |
| 分岔样本（沿 A 的历史） | `forks/{train,val_unseen}/` | 3,813 / 1,089 个分岔，52,932 / 11,568 帧 |
| 中性历史（直行到 v） | `forks/{train,val_unseen}_neutral/` | 同上分岔数；train 含第 0 步起的全部标签 |
| 完整路线历史（第 4 版） | `forks/train_full/` | 1,377 条 train 路线，起点到终点 + 2 个停止步 |

所有样本由 `scripts/build_pairs.py` → `gen_forks.py` / `gen_neutral.py` / `gen_full.py` 确定性生成；
V100 与 5060 Ti 上独立生成的统计完全一致，渲染逐像素一致。

---

## 3. 已验证的基础设施

| 检查 | 结论 |
|---|---|
| HF 打分 vs vLLM | transformers 5.8 下必须显式传 3D M-RoPE 位置（`sa/lightnav_model._forward_inputs`）；否则与 vLLM 一致的步只有 10.6% |
| 渲染 | 与评测录像 PSNR 38 dB（录像 JPEG 本身 36.5 dB）；V100 与 5060 Ti 逐像素一致 |
| 专家 | 与模型实际航点 ADE 中位 5.6 cm |
| 可行点标签 | 前方 2.8 m 内最远的可见路线点（深度判遮挡），与模型 ±1 格一致 76.6% |
| 闭环框架 | 复现 habitat-lab VelocityAction；专家自检 CFS 100%、PDR 0% |
| 完整 episode 评测 | 专家自检 SR 100%；基座 500 个 episode SR 64.4 / SPL 59.8，接近 LightNav-0 报告（68.5 / 62.8） |
| V100 fp16 | 无溢出（最大激活为上限的 24%）；与 fp32 相比贪婪输出 98.5% 相同、分支判断 100% 相同 |

---

## 4. 指标定义（与中期报告原文不同，修改报告时必须同步）

1. **共同阶段 T_s** 额外要求两条分支的参考动作相同。
2. **Same seq.** 在 LightNav 的细粒度输出上几乎恒为 0–5%，没有信息量；改报“贪婪解码分支判断”（解码轨迹离哪条参考轨迹更近）：
   **双向正确率**、**两条指令走同一分支的比例**。
3. **Both+**：精确 token 口径主要反映标签拟合；粗粒度口径与行为一致率更高。**以行为指标（贪婪分支判断、闭环）为主**。
4. **闭环进入分支**：原定义“到达分支下一节点 1 m 内”在下一节点离 v 很近时失效（专家只有 54.5%），改为几何判定
   （离 v 足够远、离开共同路段后，离某分支 1 m 内且比另一分支与共同路段都近）。CFS = 两条指令都进入对应分支；
   PDR = 到 v 之前偏离共同路段 > 1 m 的执行比例。测试从路线 A 第 t_f − 5 步开始，至多 60 步。
5. **按位置约束解码**（`--constrained`）：5 个位置各自只允许对应类别的 token。对基座、第 1、2 版无影响（1,200/1,200 输出逐 token 相同），
   对第 3 版消除约 1% 的格式错误（`act_l2` 出现在 `act_l0` 位置 → 解码失败 → 零速度 → 被当成停止）。**所有评测统一使用。**
6. **窗口诊断**：中性历史上，离 v 约 1.2 m（≈ t_f）、0.75 m、0.3 m 三处的绑定（800 对）。
7. **完整 episode**：SR / SPL / NE / OS / nDTW，与 habitat-lab 定义一致（成功半径 3 m，至多 500 步）。

---

## 5. 实验结果

> 论文用的数字一律取 §5.3–5.5 的 **V100 统一评测**（fp16 + 约束解码）。§5.6 的 5060 Ti（bf16）结果只作开发参考。

### 5.1 基座诊断（val-unseen 5,391 对，t_f 处）

| 指标 | 完整指令 | 仅后缀 |
|---|---:|---:|
| 贪婪解码双向正确 | 50.4% | 52.9% |
| 两条指令走同一分支 | 46.8% | 42.9% |
| Both+（粗粒度 / 精确） | 50.4% / 31.7% | 48.3% / 33.6% |

- 约一半配对不看指令；中期报告的预估（Both+ 76.4%）偏乐观。
- **仅后缀输入基本没有帮助**：报告中“瓶颈在进度定位”的判断不成立，难点在后缀理解本身。
- 按后缀方向词：两条后缀方向相反（90 对）61–67%；只有一条含方向词（432 对）49–56%；只靠地标（278 对）38–50%。
- 分岔前对称 KL 0.63（主要来自可行点），远高于报告预估的 0.08。

### 5.2 版本演进

| 版本（V100 tag） | 相对上一版的改动 | 动机 |
|---|---|---|
| 第 1 版（`v1_v100`） | 分岔监督只在 t_f，沿 A 的历史 | 初版 |
| 第 2 版（`v2_v100`） | 分岔监督改为 [t_f, t_v] 内随机一步，中性历史 | 第 1 版只在 t_f 变好，越靠近 v 越差 |
| 第 3 版（`v3_v100`） | 窗口内 SFT 也覆盖 l1、l2 | 第 2 版提前偏离（PDR 7.9%） |
| 仅 SFT（`abl_sft`） | 第 3 版去掉 L_branch 与 L_shared | 消融 |
| λ₁ = 0.5 / 1.0（`v3_l05` / `v3_l10`） | 第 3 版改 λ₁ | 敏感性 |
| 第 4 版（`v4a` / `v4b`，运行中） | 第 3 版 + 完整路线蒸馏（权重 1 / 3） | 修复停止行为 |

第 1–3 版在 5060 Ti 上训练（bf16），权重在 `outputs/from_5060/train/{full_coarse,window_coarse,window_sftfull}/lora_1200.pt`；
其余在 V100 上训练（fp16），在 `outputs/train/<tag>/`。

### 5.3 分岔闭环（V100，651 个分岔，%）

| 指标 | 基座 | 仅 SFT | **第 3 版** | λ₁=0.5 | λ₁=1.0 |
|---|---:|---:|---:|---:|---:|
| CFS | 43.9 | 55.9 | **58.1** | 56.4 | 57.8 |
| 单次进入正确分支 | 67.1 | 74.4 | 76.2 | 75.3 | 76.7 |
| 已进入分支中走对 | 81.4 | 84.8 | **86.3** | 84.9 | 85.3 |
| 两条指令走同一分支 | 26.3 | 22.7 | **19.4** | 22.9 | 22.3 |
| 分岔口停住 | 16.1 | 3.5 | 6.1 | 5.5 | 4.9 |
| PDR | 3.1 | 7.1 | **5.1** | 5.5 | 5.3 |

CFS 成对检验（变好 / 变差，McNemar z）：仅 SFT vs 基座 132/54，z = 5.72；第 3 版 vs 基座 143/51，z = 6.61；
**第 3 版 vs 仅 SFT 90/76，z = 1.09（不显著）**；λ₁ = 0.5 / 1.0 vs 0.2：z = −1.03 / −0.18（不显著）。
第 1、2 版的 V100 闭环重评在收尾（§6），5060 Ti 上的结果见 §5.6。

### 5.4 窗口诊断（V100，800 对；贪婪双向正确 % / 两条指令走同一分支 %）

| 离 v | 基座 | 第 1 版 | 第 2 版 | 仅 SFT | **第 3 版** | λ₁=0.5 | λ₁=1.0 |
|---|---|---|---|---|---|---|---|
| ≈1.2 m | 46.5 / 50.1 | 55.9 / 42.7 | 54.2 / 44.2 | 54.4 / 44.1 | 54.7 / 43.6 | 53.5 / 44.9 | 53.3 / 44.7 |
| ≈0.75 m | 54.2 / 43.5 | 43.8 / 54.5 | 60.9 / 36.6 | 60.7 / 37.4 | **66.3 / 31.5** | 65.8 / 32.0 | 64.6 / 33.2 |
| ≈0.3 m | 52.0 / 46.1 | 41.1 / 57.1 | 62.2 / 35.7 | 65.1 / 32.8 | 66.5 / 32.4 | 66.6 / 32.3 | 65.5 / 33.0 |

第 3 版 vs 仅 SFT：0.75 m 处 +83/−38（z = 4.09），其余两处不显著。第 3 版 vs 基座：三处 z = 4.47 / 6.74 / 7.25。

### 5.5 完整 episode（R2R-CE val-unseen）

基座（随机 500 个，`outputs/r2r/val_unseen_r2r_base.jsonl`）：SR 64.4、SPL 59.8、NE 4.43、OS 70.4、nDTW 60.2，平均 92 步，99.4% 主动停止。

第 3 版（同一批中先完成的 157 个后停止评测）与基座对比：

| | SR | SPL | NE | OS | nDTW | 平均步数 | 走满 500 步 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 基座 | 55.8 | 50.4 | 5.71 | 64.9 | 50.6 | 107 | 1.3% |
| 第 3 版 | 55.8 | **40.6** | 4.58 | 81.8 | **35.7** | **208** | **18.2%** |

成功率持平（变好 36 / 变差 36），但路径效率大幅下降：第 3 版失败而基座成功的 36 个中，26 个途中已到过终点（17 个停在别处，9 个走满 500 步）。
**原因**：训练只覆盖分岔窗口与其前的共同阶段，从未包含接近终点、应当停止的决策步。分岔处“不再停住”很可能是同一现象。

### 5.6 开发阶段结果（5060 Ti，bf16，仅作参考）

| 指标 | 基座 | 第 1 版 | 第 2 版 | 第 3 版 | 第 3 版 + 约束解码 |
|---|---:|---:|---:|---:|---:|
| CFS | 43.2 | 50.4 | 56.2 | 56.7 | 58.7 |
| 已进入分支中走对 | 81.7 | 78.9 | 84.9 | 87.7 | 87.3 |
| 两条指令走同一分支 | 25.2 | 32.4 | 22.4 | 17.8 | 19.2 |
| 分岔口停住 | 17.0 | 3.8 | 3.5 | 11.4 | 6.2 |
| PDR | 3.0 | 3.0 | 7.9 | 4.2 | 4.8 |

与 V100 结果一致（差异在 1–2 个点内）。这些结果的原始文件在 `outputs/from_5060/`。

### 5.7 主要发现（写论文时的论点）

1. 基座在分岔处约一半不看指令；仅后缀输入也不能改善 → 难点在后缀理解，不在进度定位。
2. 只监督 t_f（第 1 版）会让模型在 t_f 之后退化，CFS 的提升全部来自“不再停住”；监督整个分岔窗口（第 2 版）后才真正按指令选分支。
3. 第 2 版学会了往哪边转但没学会何时转（PDR 7.9%）；第 3 版监督 l1/l2 后 PDR 回落、绑定最好。
4. **大部分提升来自反事实数据本身**；两项约束的增益是局部的（0.75 m 处绑定 z = 4.09、PDR 7.1 → 5.1、同一分支 22.7 → 19.4），闭环 CFS 上不显著；λ₁ 不敏感。
5. 只在分岔附近训练会损害终点停止行为 → 第 4 版用完整路线蒸馏修复（待验证）。

---

## 6. 正在运行的任务（2026-11-28 21:45）

全部在 V100 上以 nohup/setsid 后台运行，日志在 `~/projects/lightnav/logs/`。

| 任务 | 显卡 | 进度 | 预计 |
|---|---|---|---|
| 第 4 版流水线 `scripts/v100_v4.sh`（日志 `v4.log`） | — | 正在生成 `forks/train_full`（三个分片，`gen_full_{0,1,2}.log`），约 22:00 完成 | — |
| ↳ v4a（`--w-full-anchor 1`），`v100_run.sh` | GPU 2 | 数据生成后自动开始训练（`run_v4a.log`） | 训练约 10 小时；之后完整 episode 200 个（约 3–4 小时）→ 窗口诊断（约 1 小时）→ 分岔闭环（约 3 小时） |
| ↳ v4b（`--w-full-anchor 3`） | GPU 0 或 1 | 等该卡上的第 1 / 2 版重评结束后自动启动（`run_v4b.log`） | 比 v4a 晚 2–3 小时 |
| 第 1、2 版 V100 重评（`v100_eval.sh`） | GPU 0 / 1 | 闭环约 230–270 / 651 | 约 11-29 01:00 前 |

**第 4 版的验收**：完整 episode 上 SPL、nDTW、平均步数回到基座水平（同一批 episode，`python scripts/r2r_summary.py r2r_base r2r_v4a r2r_v4b`），
同时分岔闭环 CFS 保持在约 58%（`closed_loop_compare.py base_v100 v3_v100 v4a v4b`）。

---

## 7. 下一步（按优先级）

1. **第 4 版出结果后**：
   - 若停止行为修复且分岔指标保住：把 v4 作为主方法，补一个“仅 SFT + 完整路线蒸馏”的消融，重做消融链（仅 SFT → + 分岔偏好 → + 共同阶段一致 → + 完整路线蒸馏）；
   - 若 SPL 仍明显低于基座：加大权重或 tail 比例，或在停止步加 SFT（停止标签已在 `train_full` 里），或降低学习率 / 迭代数；
   - 若分岔指标掉回去：在两者之间调权重。
2. 用完整 episode 评测所有候选模型（至少 200 个同一批 episode），把“通用能力不下降”写进论文。
3. 写论文 / 更新中期报告：2.2.2（T_s 定义）、2.2.3（指标定义、真实诊断数值、去掉“进度定位”结论）、方法（L_anchor 替代原始监督、完整路线蒸馏）、
   表 2-8 / 2-10 / 图 2-9 换成真实数据。报告在 5060 Ti 主机的 `zhongqi_chunjing/paper/`（GitHub `haonan-ai/zhongqi` 的 `chunjing` 分支），不在 V100 上。
4. 可选：RxR-CE 或更多随机种子，确认结论稳健。

---

## 8. V100 运行手册

### 8.1 访问与同步
- V100：`yechunjing@172.18.32.8`（研究所内网，需研究所 VPN）。用户用 VS Code Remote-SSH 连接并在其中使用 Claude。
- **V100 不能访问 GitHub、Hugging Face、pypi.nvidia.com**；能访问 PyPI、清华镜像、PyTorch 官方源、conda-forge、aihabitat、ModelScope。
- git：`~/projects/lightnav/stage_aware` 是工作副本，`origin` 指向同目录下的裸仓库 `../stage_aware.git`。
  在 V100 上改完代码：`git commit` 后 `git push origin master`（保持裸仓库同步）。git 可执行文件在 `~/anaconda3/envs/lightnav/bin/git`（系统没有 git，无 sudo），提交身份已配置为用户本人。
  GitHub 上的 `haonan-ai/zhongqi` 的 `stage_aware` 分支只能由能上 GitHub 的机器（5060 Ti 主机或用户 Mac）从裸仓库拉取后推送，作为备份。
- 5060 Ti 主机此前用专用密钥登录 V100（`~/.ssh/authorized_keys` 中备注 `stage_aware@5060ti->v100` 的一行）；不再需要时可删除该行。

### 8.2 目录
```
~/projects/lightnav/
├── LightNav-0/          上游代码（只含 src、habitat_server 等必要部分；不要修改）+ checkpoints/LightNav-0（ModelScope，SHA-256 与 HF 一致）+ data/
├── stage_aware/         我们的代码（git）；outputs/ 下是全部数据与结果（不进 git）
├── stage_aware.git/     裸仓库
├── nvidia_egl/          用户目录里的 NVIDIA EGL 库（见 8.5）
├── v100.env             运行任何脚本前先 source
├── queue.txt            评测队列（v100_queue.sh 读取；处理过的记录在 queue.txt.done）
├── logs/                所有任务日志
└── 研究进展说明.md      本文件的副本
```

### 8.3 环境
`source ~/projects/lightnav/v100.env` 设置：
- `LIGHTNAV_ENV=~/anaconda3/envs/lightnav`（Python 3.11，torch 2.10.0+cu126，transformers 5.8.0，git）——模型推理与训练；
- `HABITAT_PY=~/anaconda3/envs/lightnav_habitat/bin/python`（habitat-sim 0.3.1，与开发机逐包相同）——渲染与闭环；
- `SA_DTYPE=fp16`（V100 没有 bf16 硬件；bf16 为软件模拟，慢约 50 倍，不要用）；
- EGL 变量（见 8.5）。
模型相关脚本一律用 `./run_lightnav.sh <脚本>` 运行（它设置 PYTHONPATH 与 NVIDIA 库路径）。

### 8.4 常用命令（在 `~/projects/lightnav/stage_aware` 下，先 `source ../v100.env`）
```bash
# 一张卡的完整实验：训练 →（R2R_N>0 时）完整 episode → 窗口诊断 → 分岔闭环；额外参数覆盖第 3 版的设置
R2R_N=200 nohup setsid bash scripts/v100_run.sh <GPU> <tag> <端口> --w-full-anchor 1 > /dev/null 2>&1 &
# 评测已有模型（窗口诊断 + 分岔闭环 / 完整 episode）
nohup setsid bash scripts/v100_eval.sh <GPU> <tag> <端口> [lora.pt] > /dev/null 2>&1 &
R2R_SAMPLE=200 nohup setsid bash scripts/v100_eval_r2r.sh <GPU> <tag> <端口> [lora.pt] > /dev/null 2>&1 &
# 自动排队：queue.txt 每行 "<tag> <lora 路径或 -> [fork|r2r]"，哪张卡空出来就启动下一项
nohup setsid bash scripts/v100_queue.sh > /dev/null 2>&1 &
# 汇总
$LIGHTNAV_ENV/bin/python scripts/closed_loop_compare.py base_v100 v3_v100 <tag>      # 分岔闭环，成对检验
$LIGHTNAV_ENV/bin/python scripts/window_summary.py outputs/diag/window_base_v100.jsonl outputs/diag/window_<tag>.jsonl
$LIGHTNAV_ENV/bin/python scripts/r2r_summary.py r2r_base r2r_<tag>                    # 完整 episode，成对检验
```
结果文件：训练 `outputs/train/<tag>/{log.jsonl,lora_*.pt}`；窗口诊断 `outputs/diag/window_<tag>.jsonl`；
分岔闭环 `outputs/closed_loop/val_unseen_<tag>.jsonl`；完整 episode `outputs/r2r/val_unseen_<tag>.jsonl`。

### 8.5 注意事项
- **显卡多人共用**（kangqiming、lifan 等）。启动前看 `nvidia-smi`；他人占用时速度明显下降。每个训练约占 10–12 GB。
- 系统驱动 550.54.15 **没有 NVIDIA EGL**，habitat-sim 无法离屏渲染：已把同版本 `libnvidia-gl-550-server` 解压到 `nvidia_egl/`，由 v100.env 启用。
  habitat 日志里的 “SSD Load Failure” 是缺少语义文件（未传），无害。
- fp16 训练启用动态损失缩放；开头出现 `grad_norm=nan` 并减半 loss scale 属正常。
- 单张 V100 训练约 20–30 秒/迭代（比 5060 Ti 慢约 30%，无 FlashAttention），推理快约 1.8 倍；优势是三卡并行。
- 评测一律用 `--constrained`；不同硬件 / 精度的结果不要混在同一张表里。
- conda 是 22.9，依赖解析在 conda-forge 上会卡死：需要重建 habitat 环境时用 `env/habitat.explicit.txt` 精确清单。

---

## 9. 文件索引（`stage_aware/`）

| 文件 | 作用 |
|---|---|
| `sa/lightnav_model.py` | 输入构造、3D 位置打分、KV 缓存打分与贪婪解码、精度切换（SA_DTYPE）、按位置约束白名单 |
| `sa/expert.py`、`sa/rvq.py`、`sa/habitat_utils.py` | 专家与标签、RVQ 编解码、渲染与测地线 |
| `sa/lora.py`、`sa/train_data.py` | LoRA（不依赖 peft）、训练采样（`ForkSet`、`FullRouteSet`） |
| `scripts/build_pairs.py` → `gen_forks.py` / `gen_neutral.py` / `gen_full.py` | 配对 → 沿 A 历史 / 中性历史 / 完整路线历史与逐步标签 |
| `scripts/train.py` | 训练（`--fork-step`、`--variant`、`--g-tokens`、`--sft-tokens`、`--w-*` 各损失权重、`--w-full-anchor`） |
| `scripts/diagnose.py`、`diagnose_window.py` | t_f 处诊断、分岔窗口诊断 |
| `scripts/policy_server.py` + `closed_loop.py` / `eval_r2r.py` | 模型端 + 分岔闭环 / 完整 episode 评测 |
| `scripts/diag_summary.py`、`window_summary.py`、`closed_loop_compare.py`、`r2r_summary.py` | 汇总与成对检验 |
| `scripts/v100_run.sh`、`v100_eval.sh`、`v100_eval_r2r.sh`、`v100_queue.sh`、`v100_v4.sh` | V100 实验流水线与排队 |
| `scripts/check_dtype.py`、`check_render.py`、`check_backends.py`、`check_cached.py` | 数值、渲染、后端一致性检查 |
| `scripts/setup_v100.sh`、`env/` | V100 环境搭建与精确依赖清单 |

---

## 10. 工作约定

- 用户（叶春景，中科院自动化所硕士生）用中文交流；汇报要清楚、简洁，结论与数字要有依据，不夸大。
- **中期报告里的诊断与训练数值大多是预估**（表 2-8 LightNav-0 行、表 2-9/2-10、图 2-9、图 2-10），只有表 2-6、2-7 是真实的；不要把它们当作结果。
- 指标定义与报告原文不同的地方（§4）要明确告诉用户。
- 显卡是共用资源：长时间占用多张卡、停掉他人或自己正在跑的长任务之前，先跟用户确认。
- 不修改 `LightNav-0/` 上游代码；我们的改动都在 `stage_aware/`。
