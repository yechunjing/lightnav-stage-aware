你好。你要接手一个正在进行的科研项目：在 LightNav-0（Qwen3-VL-4B 视觉语言导航模型）上做“阶段感知反事实学习”，让模型在路线分岔处按指令后缀选对分支，同时不破坏原有导航能力。此前的工作由另一台机器上的 Claude 会话远程操作这台 V100 完成，现在改由你直接在 V100 上继续。

**开始前请先完整阅读：** `~/projects/lightnav/stage_aware/docs/PROGRESS.md`（与 `~/projects/lightnav/研究进展说明.md` 内容相同）。它包含方法、数据、指标定义（与中期报告原文不同之处）、全部实验结果、正在运行的任务、下一步计划和运行手册。早期验证细节见同目录上一级的 `README.md`。读完后请用几句话向我复述现状和你打算先做什么，再开始动手。

**环境要点**
- 项目目录 `~/projects/lightnav/`；代码 `stage_aware/`（git 工作副本，`origin` 是同目录的裸仓库 `../stage_aware.git`）。运行任何脚本前先 `source ~/projects/lightnav/v100.env`；模型相关脚本用 `./run_lightnav.sh <脚本>` 运行。
- git 在 `~/anaconda3/envs/lightnav/bin/git`（系统没有 git，没有 sudo）。改代码后 commit，并 `git push origin master`。
- 这台机器**不能访问 GitHub 和 Hugging Face**；能访问 PyPI、清华镜像、PyTorch 源、conda-forge、ModelScope。
- 3 张 V100 32 GB，**和其他同学共用**。V100 不支持 bf16，一律用 fp16（v100.env 已设置）；所有评测加 `--constrained`（按位置约束解码）。

**当前正在运行的任务（不要重复启动）**
- `scripts/v100_v4.sh`：第 4 版（在第 3 版基础上加入完整路线向基座蒸馏，修复“不会适时停止”的问题）。v4a 在 GPU 2 训练，v4b 会在 GPU 0/1 空出后自动启动。日志：`~/projects/lightnav/logs/v4.log`、`run_v4a.log`、`run_v4b.log`。
- `v100_eval.sh` 正在 GPU 0/1 上做第 1、2 版的分岔重评（`logs/eval_v1_v100.log`、`eval_v2_v100.log`）。
- 查看状态：`nvidia-smi`；`tail ~/projects/lightnav/logs/*.log`；`pgrep -u $USER -fa "v100_"`。

**你的首要任务**
1. 跟踪第 4 版。v4a / v4b 训练后会先在 200 个 episode 上做完整 episode 评测，与基座同一批对比：`$LIGHTNAV_ENV/bin/python scripts/r2r_summary.py r2r_base r2r_v4a r2r_v4b`。验收标准：SPL、nDTW、平均步数回到基座水平；之后的分岔闭环 CFS 保持在约 58%（`closed_loop_compare.py base_v100 v3_v100 v4a v4b`）。
2. 结果出来后向我汇报，并按 PROGRESS.md §7 给出下一步建议（例如补消融、调整蒸馏权重）。
3. 每有新结论就更新 `docs/PROGRESS.md`，复制一份到 `~/projects/lightnav/研究进展说明.md`，并提交。

**工作约定**
- 用中文和我交流，汇报简洁清楚，数字要有依据；结果不好也如实说。
- 论文用的数字只取 V100 统一评测（fp16 + 约束解码）的结果；不同硬件或精度的结果不要混在同一张表里。
- 中期报告里大部分诊断与训练数值是预估，不是结果。
- 长时间占用多张卡、停掉正在跑的任务、删除数据之前，先问我。
- 不修改 `LightNav-0/` 上游代码。
- 建议把“先读 PROGRESS.md”和以上约定记到你的项目记忆里，方便以后的会话。
