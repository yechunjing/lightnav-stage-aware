#!/usr/bin/env bash
# V100 上一张卡的完整实验：训练 →（可选）完整 episode 评测 → 窗口诊断（800 对）→ 闭环（651 个分岔），fp16 + 按位置约束解码。
# 环境变量 R2R_N > 0 时，训练后先在基座已评测过的 500 个 episode 中抽 R2R_N 个做完整 episode 评测（同一批，可成对比较）。
#   bash scripts/v100_run.sh <GPU> <TAG> <端口> [train.py 额外参数...]
# 例：bash scripts/v100_run.sh 0 v3_l05 6300 --w-shared 0.5
# 训练的公共部分与第 3 版相同（中性历史、分岔窗口监督、粗粒度偏好、SFT 覆盖 l1/l2），额外参数覆盖其中的权重。
set -u
source "$HOME/projects/lightnav/v100.env"
cd "$SA_WS/stage_aware"
GPU=$1; TAG=$2; PORT=$3; shift 3
export CUDA_VISIBLE_DEVICES=$GPU
LOG=$SA_WS/logs/run_$TAG.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
SPID=""; trap '[ -n "$SPID" ] && kill $SPID 2>/dev/null' EXIT
BASE="--split train --variant _neutral --fork-step window --g-tokens coarse --sft-tokens full --w-sft 1 --w-branch 1 --w-shared 0.2 --w-anchor 1"

log "1/3 训练 $TAG（GPU $GPU，$SA_DTYPE，额外参数：$*）"
./run_lightnav.sh scripts/train.py $BASE "$@" --tag "$TAG" --iters 1200 --accum 4 --save-every 300 \
  > "$SA_WS/logs/train_$TAG.log" 2>&1 || log "训练失败 rc=$?"
CK=$(ls -t "outputs/train/$TAG"/lora_*.pt 2>/dev/null | head -1)
[ -n "$CK" ] || { log "没有权重，停止"; exit 1; }
log "checkpoint: $CK"

if [ "${R2R_N:-0}" -gt 0 ]; then
  log "2a 完整 episode 评测（$R2R_N 个）"
  ./run_lightnav.sh scripts/policy_server.py --port "$PORT" --lora "$CK" --constrained > "$SA_WS/logs/server_r2r_$TAG.log" 2>&1 &
  SPID=$!
  for _ in $(seq 1 300); do grep -q "ready on" "$SA_WS/logs/server_r2r_$TAG.log" && break; sleep 3; done
  "$HABITAT_PY" scripts/eval_r2r.py --policy server --port "$PORT" --tag "r2r_$TAG" --sample "$R2R_N" --seed 1 \
    --episodes-from outputs/r2r/val_unseen_r2r_base.jsonl > "$SA_WS/logs/r2r_$TAG.log" 2>&1 || log "完整 episode 评测失败 rc=$?"
  kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; SPID=""
  log "$(tail -1 "$SA_WS/logs/r2r_$TAG.log")"
fi

log "2/3 窗口诊断（约束解码）"
./run_lightnav.sh scripts/diagnose_window.py --sample 800 --tag "$TAG" --lora "$CK" --constrained \
  > "$SA_WS/logs/window_$TAG.log" 2>&1 || log "窗口诊断失败 rc=$?"

log "3/3 闭环（约束解码）"
./run_lightnav.sh scripts/policy_server.py --port "$PORT" --lora "$CK" --constrained > "$SA_WS/logs/server_$TAG.log" 2>&1 &
SPID=$!
for _ in $(seq 1 300); do grep -q "ready on" "$SA_WS/logs/server_$TAG.log" && break; sleep 3; done
"$HABITAT_PY" scripts/closed_loop.py --split val_unseen --policy server --port "$PORT" --tag "$TAG" \
  > "$SA_WS/logs/closed_loop_$TAG.log" 2>&1 || log "闭环失败 rc=$?"
log "done"
