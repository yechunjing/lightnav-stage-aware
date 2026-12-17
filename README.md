# stage_aware：阶段感知的指令—行为对齐（研究点二）

在 LightNav-0 上研究路线分岔处的指令—行为对齐。上游代码 `../LightNav-0/` 不修改，本目录只放我们自己的代码。

> 复现步骤（环境、数据、训练、评测、对答案）见 [REPRODUCE.md](REPRODUCE.md)；
> 方法、指标定义、全部结果与版本演进见 [docs/PROGRESS.md](docs/PROGRESS.md) 和 [docs/paper_draft.md](docs/paper_draft.md)。

## 目录

```
sa/                    库代码
  paths.py             所有路径
  routes.py            R2R-CE 路线读取、分岔匹配（构建流程 ①、③ 的夹角筛选）
  fgr2r.py             FGR2R 前缀/后缀切分并映射回原文（构建流程 ②）
  lightnav_model.py    LightNav-0 输入构造、贪婪解码、teacher-forced 打分（含 KV 缓存版）
  rvq.py               轨迹码本编码 / 解码（参考轨迹 → 3 个 <act_l*> token），只依赖 numpy
  expert.py            沿参考折线行驶的专家、自我坐标变换、apos / opos 标签
  habitat_utils.py     habitat_sim 渲染、导航网格测地线（只在 habitat 环境导入）
scripts/
  build_pairs.py       生成指令级配对样本 → outputs/pairs/<split>.jsonl
  check_backends.py    HF 与 vLLM 两个后端的一致性检查
  check_render.py      habitat_sim 直接渲染与评测录像是否一致
  gen_forks.py         阶段 1：每个分岔的导航历史帧与逐步参考动作 → outputs/forks/<split>/
  viz_fork.py          画一个分岔：俯视图 + t_f 处画面与两条参考轨迹
  check_cached.py      KV 缓存打分与整段前向是否一致
  diagnose.py          阶段 2：t_f 处开环诊断 + 共同阶段 KL → outputs/diag/<split>.jsonl
  diag_summary.py      汇总诊断指标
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

**渲染等价**（`check_render.py`）：在 episode 664 记录的位姿上用 habitat_sim 直接渲染（480×270，HFOV 120°，相机高 0.88 m），
与评测时录下的画面 PSNR ≈ 38 dB，高于一次 JPEG(q=90) 压缩本身的 36.5 dB，差异只来自录像的 JPEG 压缩。

**专家标定**（`expert.py`，以 episode 664 的模型实际输出为准）：前进 0.15 m/步，行进中转角 ≤ 20°/步，
航向偏差 > 60° 时原地转 30°/步，纯追踪前视 0.6 m，位置经导航网格 `try_step` 滑动约束。
从模型实际位姿出发，专家 10 步轨迹与模型输出航点的 ADE 中位数 5.6 cm。
apos 标签取参考路线前方 2.8 m 内最远的**可见**点（按深度图判断遮挡），与模型 apos 相差 ≤ 1 格的比例 76.6%
（不考虑遮挡时 60.6%：拐角后的路线点会投影到墙上）。opos 标签为 episode 终点的投影（深度遮挡判断，不可见为 0）。

**分岔样本**（`gen_forks.py`，val-unseen）：1,089 个有向分岔（2 个两条参考轨迹始终不分离，舍弃），
覆盖 5,391 / 5,403 个指令级配对；272 条路线 A 共 11,568 帧（1.5 GB）。
train：3,813 个有向分岔（42 个不分离、4 个路线在 t_f 附近结束，舍弃），覆盖 18,663 / 18,876 个配对；1,377 条路线 A 共 52,932 帧（6.5 GB），t_f 中位数 29 步。t_f 中位数 35 步，
t_f 在到达分岔节点 v 之前中位 8 步（约 1.2 m，10 步航点的视野为 1.5 m）；t_f 处 100% 的配对轨迹 token 不同。

**共同阶段的定义**：Δ = 5 时，t < t_f − Δ 内两条参考轨迹相距 > 5 cm 的分岔仅 4.4%，轨迹 token 99% 相同；
但 apos 看前方 2.8 m，比轨迹更早进入不同分支（中位在 t_f 前 9 步就不同）。诊断与训练中共同阶段取
T_s = {t < min(t_f − Δ, t_same)}，t_same 为两条分支参考动作首次不同的决策步（中位 |T_s| = 26 步，6.3% 的分岔为空）。
报告 2.2.2 节 T_s = {t < t_f − Δ} 的表述需要相应补充。

**KV 缓存打分**（`check_cached.py`）：与整段前向的逐 token log p 在 bf16 误差内一致（≤ 0.14），贪婪解码完全相同；
一次提示编码 0.13–0.25 s。

**待定的度量问题**：t_f 处参考动作的逐 token 精确似然普遍很低（l0 约 −4.5，l1/l2 可到 −13；apos 偏 3 格即 −11），
主要反映专家标签与模型自身众数的细粒度差异。d̄ 中这部分在两条指令间相减抵消，但 Both+ 要求 Δ_A、Δ_B 各自为正，
会受标签偏差影响。`diag_summary.py` 同时给出报告口径（exact4）、粗粒度口径（apos ±1 格邻域 + l0）
与贪婪解码轨迹的分支判断，待全量结果出来后决定采用哪种。

## 在 V100 服务器上运行

V100 没有 bf16 硬件支持，快的路径只有 fp16。所有模型调用都按环境变量 `SA_DTYPE`（`bf16` 默认 | `fp16` | `fp32`）选择精度：
LightNav-0 仍以 bf16 加载，加载后整体转换；训练在 fp16 下自动启用动态损失缩放。换精度后，基座也要在同一精度下重测，
不能直接与本机 bf16 的数值对比。`scripts/check_dtype.py` 检查 fp16 是否溢出、与 bf16 结果的一致率。

- 环境与数据：`scripts/setup_v100.sh {code|ckpt|data|env_lightnav|env_habitat|regen|check}`（逐段执行）。
  只需 MP3D 的 `.glb` 与 `.navmesh`（6 GB），权重从 Hugging Face 下载；MP3D 协议禁止公开再分发，只能机器间直接拷贝。
- V100 上的布局：项目 `~/projects/lightnav/{LightNav-0,stage_aware}`，conda 命名环境 `lightnav`（推理 / 训练，含 git）与 `lightnav_habitat`（渲染）；`source ~/projects/lightnav/v100.env` 设置 `LIGHTNAV_ENV`、`HABITAT_PY`、`SA_DTYPE=fp16`。
- V100 可访问 PyPI / 清华镜像 / PyTorch 官方源 / conda-forge / aihabitat / ModelScope，不能访问 GitHub 与 Hugging Face；代码与数据经用户 Mac 的反向隧道（本机 `ssh v100`）传输（`scripts/transfer_v100.sh`）。
- 多卡：训练不分片，每组配置占一张卡并行；诊断与闭环用 `scripts/multi_gpu.sh {closed_loop|window|diag} <tag> [lora]`
  按连续分片拆到 `GPUS` 指定的卡上，跑完自动合并。
- V100 的驱动（550.54.15，.run 安装）没有带 NVIDIA EGL，habitat-sim 无法离屏渲染；按 `setup_v100.sh egl` 在用户目录放入同版本的 `libnvidia-gl` 库后，V100 渲染与本机逐像素一致（PSNR 138 dB）。
