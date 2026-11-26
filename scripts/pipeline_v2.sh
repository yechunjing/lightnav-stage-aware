#!/usr/bin/env bash
# 第 2 版：分岔窗口监督（中性历史）。冒烟测试 → 训练 → 窗口诊断 → 闭环 → 与基座、第 1 版对比
# 用法：setsid nohup bash scripts/pipeline_v2.sh > outputs/pipeline/v2_nohup.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
TAG=window_coarse
P=outputs/pipeline; LOG=$P/v2_$TAG.log
HAB=/home/ubuntu/miniforge3/envs/habitat/bin/python
PY=/home/ubuntu/miniforge3/bin/python
SPID=""
step() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
stop_server() { if [ -n "$SPID" ]; then kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; SPID=""; fi; }
trap stop_server EXIT
COMMON="--split train --variant _neutral --fork-step window --g-tokens coarse --w-sft 1 --w-branch 1 --w-shared 0.2 --w-anchor 1"

step "等待 train 中性历史生成结束"
while pgrep -f "[g]en_neutral.py --split train" > /dev/null; do sleep 30; done
[ -f outputs/forks/train_neutral/forks.jsonl ] || { step "FAILED: train 中性历史不存在"; exit 1; }

step "冒烟测试"
rm -rf outputs/train/smoke_v2
if ./run_lightnav.sh scripts/train.py $COMMON --tag smoke_v2 --iters 3 --accum 1 --log-every 1 --save-every 100 \
     > $P/v2_smoke.log 2>&1 && grep -q '"iter": 3' outputs/train/smoke_v2/log.jsonl; then
  step "smoke ok"; rm -rf outputs/train/smoke_v2
else
  step "FAILED: 冒烟测试失败，见 $P/v2_smoke.log"; exit 1
fi

step "1/4 训练 $TAG"
./run_lightnav.sh scripts/train.py $COMMON --tag $TAG --iters 1200 --accum 4 --save-every 300 \
  > $P/train_$TAG.log 2>&1 || step "training failed rc=$?"
CK=$(ls -t outputs/train/$TAG/lora_*.pt 2>/dev/null | head -1)
[ -n "$CK" ] || { step "FAILED: 没有权重"; exit 1; }
step "checkpoint: $CK"

step "2/4 窗口诊断（800 对，与基座 / 第 1 版同一批）"
./run_lightnav.sh scripts/diagnose_window.py --sample 800 --tag $TAG --lora "$CK" > $P/window_$TAG.log 2>&1 \
  || step "window diagnosis failed rc=$?"
$PY scripts/window_summary.py outputs/diag/window_base.jsonl outputs/diag/window_full_coarse.jsonl \
  outputs/diag/window_$TAG.jsonl > $P/window_summary_v2.txt 2>&1

step "3/4 闭环"
./run_lightnav.sh scripts/policy_server.py --port 6113 --lora "$CK" > $P/server_6113.log 2>&1 &
SPID=$!
for _ in $(seq 1 200); do grep -q "ready on" $P/server_6113.log && break; sleep 3; done
$HAB scripts/closed_loop.py --split val_unseen --policy server --port 6113 --tag $TAG \
  > $P/closed_loop_$TAG.log 2>&1 || step "closed loop failed rc=$?"
stop_server

step "4/4 汇总"
$PY scripts/closed_loop_compare.py base full_coarse $TAG > $P/closed_loop_compare_v2.txt 2>&1
step "done → $P/window_summary_v2.txt, $P/closed_loop_compare_v2.txt"
