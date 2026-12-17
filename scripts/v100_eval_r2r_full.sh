#!/usr/bin/env bash
# 全量 val_unseen（1,839 个 episode，与 LightNav-0 论文一致）的 R2R-CE 评测，fp16 + 按位置约束解码。
#   bash scripts/v100_eval_r2r_full.sh <GPU> <TAG> <端口> <分片 i/n> [lora.pt]
#   TAG 例如 r2r_base_full / r2r_v4a_full；结果 outputs/r2r/val_unseen_<TAG>.shard{i}of{n}.jsonl
#   r2r_summary.py 会自动合并分片；结果文件已存在时续跑。
set -u
source "$HOME/projects/lightnav/v100.env"
cd "$SA_WS/stage_aware"
GPU=$1; TAG=$2; PORT=$3; SHARD=$4; LORA=${5:-}
export CUDA_VISIBLE_DEVICES=$GPU
SUF=".shard${SHARD//\//of}"
LOG=$SA_WS/logs/eval_r2r_$TAG$SUF.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
LARG=(); [ -n "$LORA" ] && LARG=(--lora "$LORA")
./run_lightnav.sh scripts/policy_server.py --port "$PORT" --constrained "${LARG[@]}" > "$SA_WS/logs/server_r2r_$TAG$SUF.log" 2>&1 &
SPID=$!; trap 'kill $SPID 2>/dev/null' EXIT
for _ in $(seq 1 300); do grep -q "ready on" "$SA_WS/logs/server_r2r_$TAG$SUF.log" && break; sleep 3; done
log "R2R-CE val_unseen 全量 1839 个 episode（分片 $SHARD）：$TAG（GPU $GPU，${LORA:-基座}）"
"$HABITAT_PY" scripts/eval_r2r.py --policy server --port "$PORT" --tag "$TAG" --sample 0 --seed 0 --shard "$SHARD" \
  > "$SA_WS/logs/r2r_$TAG$SUF.log" 2>&1 || log "失败 rc=$?"
tail -1 "$SA_WS/logs/r2r_$TAG$SUF.log" | tee -a "$LOG"
log "done"
