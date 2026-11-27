#!/usr/bin/env bash
# V100 上一个模型的完整 episode R2R-CE 评测（SR / SPL / NE / OS / nDTW），fp16 + 按位置约束解码。
#   bash scripts/v100_eval_r2r.sh <GPU> <TAG> <端口> [lora.pt]      不给 lora 即评测基座；episode 数由 R2R_SAMPLE 指定（默认 500）
set -u
source "$HOME/projects/lightnav/v100.env"
cd "$SA_WS/stage_aware"
GPU=$1; TAG=$2; PORT=$3; LORA=${4:-}; N=${R2R_SAMPLE:-500}
export CUDA_VISIBLE_DEVICES=$GPU
LOG=$SA_WS/logs/eval_r2r_$TAG.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
LARG=(); [ -n "$LORA" ] && LARG=(--lora "$LORA")
./run_lightnav.sh scripts/policy_server.py --port "$PORT" --constrained "${LARG[@]}" > "$SA_WS/logs/server_r2r_$TAG.log" 2>&1 &
SPID=$!; trap 'kill $SPID 2>/dev/null' EXIT
for _ in $(seq 1 300); do grep -q "ready on" "$SA_WS/logs/server_r2r_$TAG.log" && break; sleep 3; done
log "R2R-CE val_unseen $N episodes：$TAG（GPU $GPU，${LORA:-基座}）"
"$HABITAT_PY" scripts/eval_r2r.py --policy server --port "$PORT" --tag "$TAG" --sample "$N" --seed 0 \
  > "$SA_WS/logs/r2r_$TAG.log" 2>&1 || log "失败 rc=$?"
tail -1 "$SA_WS/logs/r2r_$TAG.log" | tee -a "$LOG"
log "done"
