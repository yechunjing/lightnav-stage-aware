#!/usr/bin/env bash
# 第 3 版：第 2 版 + 分岔窗口内 SFT 覆盖细粒度码字 l1、l2（--sft-tokens full）。冒烟测试 → 训练 → 窗口诊断 → 闭环 → 与基座、第 1 版对比
# 用法：setsid nohup bash scripts/pipeline_v3.sh > outputs/pipeline/v3_nohup.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
TAG=window_sftfull
P=outputs/pipeline; LOG=$P/v3_$TAG.log
HAB=/home/ubuntu/miniforge3/envs/habitat/bin/python
PY=/home/ubuntu/miniforge3/bin/python
SPID=""
step() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
stop_server() { if [ -n "$SPID" ]; then kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; SPID=""; fi; }
trap stop_server EXIT
COMMON="--split train --variant _neutral --fork-step window --g-tokens coarse --sft-tokens full --w-sft 1 --w-branch 1 --w-shared 0.2 --w-anchor 1"

step "等待第 2 版流水线结束"
while pgrep -f "[p]ipeline_v2.sh" > /dev/null; do sleep 30; done
[ -f outputs/forks/train_neutral/forks.jsonl ] || { step "FAILED: train 中性历史不存在"; exit 1; }

step "冒烟测试"
rm -rf outputs/train/smoke_v3
if ./run_lightnav.sh scripts/train.py $COMMON --tag smoke_v3 --iters 3 --accum 1 --log-every 1 --save-every 100 \
     > $P/v3_smoke.log 2>&1 && grep -q '"iter": 3' outputs/train/smoke_v3/log.jsonl; then
  step "smoke ok"; rm -rf outputs/train/smoke_v3
else
  step "FAILED: 冒烟测试失败，见 $P/v3_smoke.log"; exit 1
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
  outputs/diag/window_window_coarse.jsonl outputs/diag/window_$TAG.jsonl > $P/window_summary_v3.txt 2>&1

step "3/4 闭环"
./run_lightnav.sh scripts/policy_server.py --port 6114 --lora "$CK" > $P/server_6114.log 2>&1 &
SPID=$!
for _ in $(seq 1 200); do grep -q "ready on" $P/server_6114.log && break; sleep 3; done
$HAB scripts/closed_loop.py --split val_unseen --policy server --port 6114 --tag $TAG \
  > $P/closed_loop_$TAG.log 2>&1 || step "closed loop failed rc=$?"
stop_server

step "4/4 汇总"
$PY scripts/closed_loop_compare.py base full_coarse window_coarse $TAG > $P/closed_loop_compare_v3.txt 2>&1
step "done → $P/window_summary_v3.txt, $P/closed_loop_compare_v3.txt"
