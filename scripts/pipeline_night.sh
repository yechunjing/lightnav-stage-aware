#!/usr/bin/env bash
# 无人值守流水线（显存只够一个模型，所以严格串行）：
#   1 基座开环诊断（续跑）→ 2 训练 → 3 训练后模型开环诊断（1000 对随机子集）
#   → 4 训练后模型闭环 → 5 基座闭环 → 6 汇总到 outputs/pipeline/summary_<tag>.txt
# 用法：setsid nohup bash scripts/pipeline_night.sh full_coarse > outputs/pipeline/nohup.log 2>&1 &
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"
TAG=${1:-full_coarse}
P=outputs/pipeline
mkdir -p $P
LOG=$P/night_$TAG.log
HAB=/home/ubuntu/miniforge3/envs/habitat/bin/python
PY=/home/ubuntu/miniforge3/bin/python
SPID=""

step() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
stop_server() { if [ -n "$SPID" ]; then kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; SPID=""; fi; }
trap stop_server EXIT
start_server() {   # $1 = port, 其余参数传给 policy_server
  local port=$1; shift
  ./run_lightnav.sh scripts/policy_server.py --port "$port" "$@" > "$P/server_$port.log" 2>&1 &
  SPID=$!
  for _ in $(seq 1 200); do
    grep -q "ready on" "$P/server_$port.log" && return 0
    kill -0 "$SPID" 2>/dev/null || return 1
    sleep 3
  done
  return 1
}
closed_loop() {    # $1 = tag, $2 = port, 其余参数传给 policy_server
  local tag=$1 port=$2; shift 2
  if start_server "$port" "$@"; then
    $HAB scripts/closed_loop.py --split val_unseen --policy server --port "$port" --tag "$tag" \
      > "$P/closed_loop_$tag.log" 2>&1 || step "closed loop $tag failed rc=$?"
  else
    step "policy server for $tag failed to start"
  fi
  stop_server
}

step "1/6 基座开环诊断（续跑）"
./run_lightnav.sh scripts/diagnose.py --split val_unseen >> outputs/diag/val_unseen.log 2>&1 || step "base diagnosis failed rc=$?"

step "2/6 训练 $TAG"
./run_lightnav.sh scripts/train.py --split train --tag "$TAG" --g-tokens coarse \
  --w-sft 1 --w-branch 1 --w-shared 0.2 --w-anchor 1 --iters 1200 --accum 4 --save-every 300 \
  > "$P/train_$TAG.log" 2>&1 || step "training failed rc=$?"
CK=$(ls -t outputs/train/"$TAG"/lora_*.pt 2>/dev/null | head -1)
step "checkpoint: ${CK:-<none>}"

if [ -n "$CK" ]; then
  step "3/6 训练后模型开环诊断（1000 对）"
  ./run_lightnav.sh scripts/diagnose.py --split val_unseen --lora "$CK" --sample 1000 --seed 0 \
    --out outputs/diag/val_unseen_${TAG}_s1000.jsonl > "$P/diag_$TAG.log" 2>&1 || step "trained diagnosis failed rc=$?"
  step "4/6 训练后模型闭环"
  closed_loop "$TAG" 6112 --lora "$CK"
fi

step "5/6 基座闭环"
closed_loop base 6111

step "6/6 汇总"
S=$P/summary_$TAG.txt
{
  echo "==== 训练日志（最后 3 条）"; tail -3 outputs/train/"$TAG"/log.jsonl 2>/dev/null
  if [ -f outputs/diag/val_unseen_${TAG}_s1000.jsonl ]; then
    echo; echo "==== 开环：基座（同一 1000 对）"
    $PY scripts/diag_summary.py outputs/diag/val_unseen.jsonl --pairs-from outputs/diag/val_unseen_${TAG}_s1000.jsonl
    echo; echo "==== 开环：$TAG"
    $PY scripts/diag_summary.py outputs/diag/val_unseen_${TAG}_s1000.jsonl
  fi
  echo; echo "==== 开环：基座（全部配对）"
  $PY scripts/diag_summary.py outputs/diag/val_unseen.jsonl
  echo; echo "==== 闭环"
  for t in base "$TAG"; do echo "-- $t"; tail -1 "$P/closed_loop_$t.log" 2>/dev/null; done
} > "$S" 2>&1
step "done → $S"
