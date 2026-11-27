#!/usr/bin/env bash
# V100 自动排队：哪张卡空出来，就把队列里的下一个评测任务放上去（在 V100 上 nohup 运行，不依赖隧道）。
# 空闲判定：本账号在该卡上没有计算进程，且剩余显存 ≥ NEED_MB；任务所需的 LoRA 文件存在。
#   队列文件每行：<TAG> <LoRA 路径或 - 表示基座> [fork|r2r]；fork（默认）= 窗口诊断 + 分岔闭环，r2r = 完整 episode 评测
#   处理过的行记入 queue.done；队列文件可以随时追加新行
set -u
W=$HOME/projects/lightnav; cd "$W/stage_aware"
Q=${1:-$W/queue.txt}; DONE=$Q.done; LOG=$W/logs/queue.log
NEED_MB=${NEED_MB:-14000}; PORT0=6400
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
touch "$DONE"; log "queue started: $Q"
mine_on_gpu() {   # 本账号在 GPU $1 上是否有计算进程
  local uuid; uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$1" '$1==i {print $2}')
  nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u="$uuid" '$1==u {print $2}' |
    while read -r p; do [ "$(ps -o user= -p "$p" 2>/dev/null | xargs)" = "$USER" ] && echo yes && break; done
}
n=0
while true; do
  next=$(grep -v -x -F -f "$DONE" "$Q" | grep -v '^\s*$' | head -1)
  [ -z "$next" ] && { log "queue empty, exit"; exit 0; }
  read -r tag lora kind <<< "$next"; kind=${kind:-fork}
  script=scripts/v100_eval.sh; [ "$kind" = r2r ] && script=scripts/v100_eval_r2r.sh
  if [ "$lora" != "-" ] && [ ! -f "$lora" ]; then sleep 60; continue; fi      # 权重还没传到
  launched=""
  for g in 0 1 2; do
    free=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v i=$g '$1==i {print $2}')
    if [ -z "$(mine_on_gpu $g)" ] && [ "${free:-0}" -ge "$NEED_MB" ] && ! pgrep -u "$USER" -f "v100_(eval|eval_r2r|run).sh $g " > /dev/null; then
      L=(); [ "$lora" != "-" ] && L=("$lora")
      nohup setsid bash $script $g "$tag" $((PORT0 + n)) "${L[@]}" > /dev/null 2>&1 < /dev/null &
      n=$((n + 1)); echo "$next" >> "$DONE"; log "launched $tag ($kind) on GPU $g (free ${free} MiB)"; launched=1; sleep 120; break
    fi
  done
  [ -z "$launched" ] && sleep 60
done
