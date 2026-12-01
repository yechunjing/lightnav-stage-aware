#!/usr/bin/env bash
# V100 上的单个任务（由 v100_queue2.sh 调用，也可手动运行），fp16 + 按位置约束解码。
#   bash scripts/v100_job.sh <GPU> <端口> <类型> <TAG> <LoRA 路径或 -> [额外参数...]
# 类型：
#   goal    分岔起点到终点的闭环（closed_loop.py --to-goal）；额外参数可为分片 i/n
#   fork    原口径分岔闭环（至多 60 步，进入分支即结束）
#   window  窗口诊断（800 对）；额外参数传给 diagnose_window.py（如 --split train，此时 TAG 要与 val 的区分开）
#   r2r     完整 episode：基座 500 个中按 seed 1 抽 R2R_N 个（默认 200，与第 4 版同一批）；结果 tag 为 r2r_<TAG>
#   dagger  反事实 DAgger 采集（closed_loop.py --record，train 分岔）；额外参数为分片 i/n
#   train   训练（第 3 版公共设置 + 额外参数），完成后把 window / r2r / goal 0/2 / goal 1/2 追加到队列 $QUEUE
set -u
source "$HOME/projects/lightnav/v100.env"
cd "$SA_WS/stage_aware"
GPU=$1; PORT=$2; KIND=$3; TAG=$4; LORA=$5; shift 5
export CUDA_VISIBLE_DEVICES=$GPU
SUF=""; { [ "$KIND" = goal ] || [ "$KIND" = dagger ]; } && [ -n "${1:-}" ] && SUF="_${1//\//of}"     # 分片后缀，如 _0of2
LOG=$SA_WS/logs/job_${KIND}_$TAG$SUF.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
LARG=(); [ "$LORA" != "-" ] && LARG=(--lora "$LORA")
SPID=""; trap '[ -n "$SPID" ] && kill $SPID 2>/dev/null' EXIT
start_server() {   # $1 = 日志名
  ./run_lightnav.sh scripts/policy_server.py --port "$PORT" --constrained "${LARG[@]}" > "$SA_WS/logs/$1" 2>&1 &
  SPID=$!
  for _ in $(seq 1 300); do grep -q "ready on" "$SA_WS/logs/$1" && return 0; sleep 3; done
  log "server 未就绪"; return 1
}
log "开始 $KIND $TAG（GPU $GPU，端口 $PORT，${LORA}，额外参数：$*）"
case $KIND in
  goal)
    SH=(); [ -n "${1:-}" ] && SH=(--shard "$1")
    start_server "server_goal_$TAG$SUF.log" || exit 1
    "$HABITAT_PY" scripts/closed_loop.py --split val_unseen --policy server --port "$PORT" --tag "$TAG" --to-goal "${SH[@]}" \
      > "$SA_WS/logs/closed_loop_goal_$TAG$SUF.log" 2>&1 || log "失败 rc=$?"
    tail -1 "$SA_WS/logs/closed_loop_goal_$TAG$SUF.log" | tee -a "$LOG" ;;
  dagger)    # 反事实 DAgger 采集：额外参数 = 分片 i/n（train 分岔，cases 文件 outputs/dagger/cases_600.txt）
    SH=(); [ -n "${1:-}" ] && SH=(--shard "$1")
    start_server "server_dagger_$TAG$SUF.log" || exit 1
    "$HABITAT_PY" scripts/closed_loop.py --split train --policy server --port "$PORT" --tag "$TAG" --record \
      --cases "${DAGGER_CASES:-outputs/dagger/cases_600.txt}" "${SH[@]}" > "$SA_WS/logs/dagger_$TAG$SUF.log" 2>&1 || log "失败 rc=$?"
    tail -2 "$SA_WS/logs/dagger_$TAG$SUF.log" | tee -a "$LOG" ;;
  fork)
    start_server "server_$TAG.log" || exit 1
    "$HABITAT_PY" scripts/closed_loop.py --split val_unseen --policy server --port "$PORT" --tag "$TAG" \
      > "$SA_WS/logs/closed_loop_$TAG.log" 2>&1 || log "失败 rc=$?" ;;
  window)
    ./run_lightnav.sh scripts/diagnose_window.py --sample 800 --tag "$TAG" --constrained "${LARG[@]}" "$@" \
      > "$SA_WS/logs/window_$TAG.log" 2>&1 || log "失败 rc=$?" ;;
  r2r)
    start_server "server_r2r_$TAG.log" || exit 1
    "$HABITAT_PY" scripts/eval_r2r.py --policy server --port "$PORT" --tag "r2r_$TAG" --sample "${R2R_N:-200}" --seed 1 \
      --episodes-from outputs/r2r/val_unseen_r2r_base.jsonl > "$SA_WS/logs/r2r_$TAG.log" 2>&1 || log "失败 rc=$?"
    tail -1 "$SA_WS/logs/r2r_$TAG.log" | tee -a "$LOG" ;;
  train)
    BASE="--split train --variant _neutral --fork-step window --g-tokens coarse --sft-tokens full --w-sft 1 --w-branch 1 --w-shared 0.2 --w-anchor 1"
    ./run_lightnav.sh scripts/train.py $BASE "$@" --tag "$TAG" --iters 1200 --accum 4 --save-every 300 \
      > "$SA_WS/logs/train_$TAG.log" 2>&1 || { log "训练失败 rc=$?"; exit 1; }
    CK=$SA_WS/stage_aware/outputs/train/$TAG/lora_1200.pt
    [ -f "$CK" ] || { log "没有 lora_1200.pt，不追加评测"; exit 1; }
    Q=${QUEUE:-$SA_WS/queue2.txt}
    printf '%s\n' "window $TAG $CK --skip-suffix" "goal $TAG $CK 0/2" "goal $TAG $CK 1/2" "r2r $TAG $CK" >> "$Q"
    log "checkpoint $CK；已追加评测到 $Q" ;;
  *) log "未知类型 $KIND"; exit 1 ;;
esac
log "done"
