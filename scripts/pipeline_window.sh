#!/usr/bin/env bash
# 分岔窗口诊断流水线：等今晚的流水线（基座闭环）结束 → 重画总览图 → 冒烟测试 → 基座 / 训练后窗口诊断 → 汇总
# 用法：setsid nohup bash scripts/pipeline_window.sh > outputs/pipeline/window_nohup.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
P=outputs/pipeline; LOG=$P/window.log
HAB=/home/ubuntu/miniforge3/envs/habitat/bin/python
PY=/home/ubuntu/miniforge3/bin/python
CK=outputs/train/full_coarse/lora_1200.pt
step() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

step "等待今晚流水线与中性历史生成结束"
while pgrep -f "[p]ipeline_night.sh" > /dev/null || pgrep -f "[g]en_neutral.py" > /dev/null; do sleep 30; done
[ -f outputs/forks/val_unseen_neutral/forks.jsonl ] || { step "FAILED: 中性历史不存在"; exit 1; }

step "重画总览图（基座闭环已完成）"
$HAB scripts/fig_progress.py > $P/fig_progress.log 2>&1 || step "fig_progress failed rc=$?"

step "冒烟测试"
rm -f outputs/diag/window_smoke.jsonl
if ./run_lightnav.sh scripts/diagnose_window.py --sample 2 --tag smoke > $P/window_smoke.log 2>&1 \
   && [ "$(wc -l < outputs/diag/window_smoke.jsonl)" = 2 ]; then
  step "smoke ok"; rm -f outputs/diag/window_smoke.jsonl
else
  step "FAILED: 冒烟测试失败，见 $P/window_smoke.log"; exit 1
fi

step "基座窗口诊断（800 对）"
./run_lightnav.sh scripts/diagnose_window.py --sample 800 --tag base > $P/window_base.log 2>&1 || step "base failed rc=$?"
step "训练后模型窗口诊断（800 对，同一批）"
./run_lightnav.sh scripts/diagnose_window.py --sample 800 --tag full_coarse --lora $CK > $P/window_full_coarse.log 2>&1 \
  || step "trained failed rc=$?"

$PY scripts/window_summary.py outputs/diag/window_base.jsonl outputs/diag/window_full_coarse.jsonl > $P/window_summary.txt 2>&1
step "done → $P/window_summary.txt"
