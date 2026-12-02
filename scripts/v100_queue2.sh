#!/usr/bin/env bash
# V100 自动排队（第二版）：每张卡最多同时放 MAX_PER_GPU 个本账号的任务，剩余显存 ≥ NEED_MB 才放；
# 按队列顺序取第一个“可以启动”的行（LoRA 文件已存在），不因某一行的权重未生成而阻塞后面的行。
#   队列文件每行：<类型> <TAG> <LoRA 路径或 -> [额外参数...]（类型见 v100_job.sh）；处理过的行记入 <队列>.done；可随时追加
#   nohup setsid bash scripts/v100_queue2.sh [队列文件] > /dev/null 2>&1 &
set -u
W=$HOME/projects/lightnav; cd "$W/stage_aware"
Q=${1:-$W/queue2.txt}; DONE=$Q.done; LOG=$W/logs/queue2.log
NEED_MB=${NEED_MB:-13500}; MAX_PER_GPU=${MAX_PER_GPU:-2}; PORT0=${PORT0:-6800}; GPUS=${GPUS:-"0 1 2"}
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
touch "$Q" "$DONE"; log "queue started: $Q（每卡至多 $MAX_PER_GPU 个任务，需要 ${NEED_MB} MiB）"
jobs_on_gpu() {   # 本账号在 GPU $1 上的任务数（新旧流水线脚本都算）
  pgrep -u "$USER" -f "v100_(job|eval|eval_r2r|run)\.sh $1 " | wc -l
}
n=0
while true; do
  mapfile -t pending < <(grep -v -x -F -f "$DONE" "$Q" | grep -v '^\s*$')
  if [ ${#pending[@]} -eq 0 ]; then
    # 队列空时不退出（训练脚本或手动可能随时追加任务）；创建 <队列>.stop 文件可让它退出
    [ -f "$Q.stop" ] && { log "stop file found, exit"; rm -f "$Q.stop"; exit 0; }
    sleep 60; continue
  fi
  launched=""
  for line in "${pending[@]}"; do
    read -r kind tag lora extra <<< "$line"
    [ "$lora" != "-" ] && [ ! -f "$lora" ] && continue
    for g in $(for x in $GPUS; do echo "$(jobs_on_gpu "$x") $x"; done | sort -n | awk '{print $2}'); do   # 任务最少的卡优先
      free=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v i="$g" '$1==i {print $2}')
      if [ "$(jobs_on_gpu "$g")" -lt "$MAX_PER_GPU" ] && [ "${free:-0}" -ge "$NEED_MB" ]; then
        port=$((PORT0 + n)); n=$((n + 1))
        while ss -ltnH 2>/dev/null | awk '{print $4}' | grep -q ":$port\$"; do port=$((PORT0 + n)); n=$((n + 1)); done   # 跳过已占用端口（队列重启后计数从头开始）
        # shellcheck disable=SC2086
        nohup setsid bash scripts/v100_job.sh "$g" "$port" "$kind" "$tag" "$lora" $extra > /dev/null 2>&1 < /dev/null &
        echo "$line" >> "$DONE"; log "launched [$line] on GPU $g（free ${free} MiB，端口 $port）"; launched=1
        break
      fi
    done
    [ -n "$launched" ] && break
  done
  if [ -n "$launched" ]; then sleep 240; else sleep 60; fi    # 等模型加载完、显存占用稳定后再判断下一项
done
