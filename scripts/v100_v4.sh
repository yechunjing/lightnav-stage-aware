#!/usr/bin/env bash
# 第 4 版（V100 上 nohup 运行）：三卡并行生成完整路线数据 → GPU 2 训练 v4a（全程蒸馏权重 1）
# → 等 GPU 0 或 1 上的评测结束后训练 v4b（权重 3）。两者都先做完整 episode 评测（200 个），再做分岔评测。
set -u
source "$HOME/projects/lightnav/v100.env"; cd "$SA_WS/stage_aware"
LOG=$SA_WS/logs/v4.log; log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
log "1/3 生成 train 完整路线数据（3 个分片）"
for i in 0 1 2; do CUDA_VISIBLE_DEVICES=$i "$HABITAT_PY" scripts/gen_full.py --split train --shard $i/3 > "$SA_WS/logs/gen_full_$i.log" 2>&1 & done
wait
log "完整路线数据：$(cat outputs/forks/train_full/full*.jsonl | wc -l) 条路线，$(du -sh outputs/forks/train_full | cut -f1)"
V4="--variant _neutral --fork-step window --g-tokens coarse --sft-tokens full --full-tail 15 --full-tail-prob 0.5"
log "2/3 v4a（GPU 2，--w-full-anchor 1）"
R2R_N=200 nohup setsid bash scripts/v100_run.sh 2 v4a 6600 $V4 --w-full-anchor 1 > /dev/null 2>&1 < /dev/null &
log "3/3 等 GPU 0 或 1 空出后启动 v4b（--w-full-anchor 3）"
while true; do
  for g in 0 1; do
    if ! pgrep -u "$USER" -f "v100_(eval|eval_r2r|run).sh $g " > /dev/null; then
      R2R_N=200 nohup setsid bash scripts/v100_run.sh $g v4b 6601 $V4 --w-full-anchor 3 > /dev/null 2>&1 < /dev/null &
      log "v4b launched on GPU $g"; exit 0
    fi
  done
  sleep 60
done
