#!/usr/bin/env bash
# V100 上评测一个已训练模型（或基座）：窗口诊断（800 对）→ 闭环（651 个分岔），fp16 + 按位置约束解码。
#   bash scripts/v100_eval.sh <GPU> <TAG> <端口> [lora.pt]      不给 lora 即评测基座
set -u
source "$HOME/projects/lightnav/v100.env"
cd "$SA_WS/stage_aware"
GPU=$1; TAG=$2; PORT=$3; LORA=${4:-}
export CUDA_VISIBLE_DEVICES=$GPU
LOG=$SA_WS/logs/eval_$TAG.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
LARG=(); [ -n "$LORA" ] && LARG=(--lora "$LORA")
SPID=""; trap '[ -n "$SPID" ] && kill $SPID 2>/dev/null' EXIT
log "1/2 窗口诊断 $TAG（GPU $GPU，${LORA:-基座}）"
./run_lightnav.sh scripts/diagnose_window.py --sample 800 --tag "$TAG" --constrained "${LARG[@]}" \
  > "$SA_WS/logs/window_$TAG.log" 2>&1 || log "窗口诊断失败 rc=$?"
log "2/2 闭环"
./run_lightnav.sh scripts/policy_server.py --port "$PORT" --constrained "${LARG[@]}" > "$SA_WS/logs/server_$TAG.log" 2>&1 &
SPID=$!
for _ in $(seq 1 300); do grep -q "ready on" "$SA_WS/logs/server_$TAG.log" && break; sleep 3; done
"$HABITAT_PY" scripts/closed_loop.py --split val_unseen --policy server --port "$PORT" --tag "$TAG" \
  > "$SA_WS/logs/closed_loop_$TAG.log" 2>&1 || log "闭环失败 rc=$?"
log "done"
