#!/usr/bin/env bash
# 多卡并行（V100 × N）。每个分片绑定一张卡（CUDA_VISIBLE_DEVICES），跑完按分片顺序合并。
#
#   GPUS="0 1 2" SA_DTYPE=fp16 bash scripts/multi_gpu.sh closed_loop <tag> [lora.pt]
#   GPUS="0 1 2" SA_DTYPE=fp16 bash scripts/multi_gpu.sh window      <tag> [lora.pt]   # 窗口诊断 800 对
#   GPUS="0 1 2" SA_DTYPE=fp16 bash scripts/multi_gpu.sh diag        <tag> [lora.pt]   # t_f 处诊断，1000 对子集
#
# 训练不分片：三组配置各占一张卡，直接并行启动 train.py 即可，例如
#   CUDA_VISIBLE_DEVICES=0 SA_DTYPE=fp16 ./run_lightnav.sh scripts/train.py --tag v3_l05 ... &
set -u
cd "$(dirname "$0")/.."
KIND=$1; TAG=$2; LORA=${3:-}
GPUS=${GPUS:-"0 1 2"}
read -ra G <<< "$GPUS"; N=${#G[@]}
HAB=${HABITAT_PY:-/home/ubuntu/miniforge3/envs/habitat/bin/python}
LOG=outputs/pipeline/multi_${KIND}_${TAG}; mkdir -p "$LOG"
LARG=(); [ -n "$LORA" ] && LARG=(--lora "$LORA")
PIDS=(); SPIDS=()
cleanup() { for p in "${SPIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

for i in $(seq 0 $((N - 1))); do
  gpu=${G[$i]}; sh="$i/$N"
  case $KIND in
    closed_loop)
      port=$((6200 + i))
      CUDA_VISIBLE_DEVICES=$gpu ./run_lightnav.sh scripts/policy_server.py --port $port "${LARG[@]}" > "$LOG/server_$i.log" 2>&1 &
      SPIDS+=($!)
      ( for _ in $(seq 1 300); do grep -q "ready on" "$LOG/server_$i.log" && break; sleep 3; done
        CUDA_VISIBLE_DEVICES=$gpu $HAB scripts/closed_loop.py --split val_unseen --policy server --port $port \
          --tag "$TAG" --shard "$sh" > "$LOG/shard_$i.log" 2>&1 ) &
      PIDS+=($!) ;;
    window)
      CUDA_VISIBLE_DEVICES=$gpu ./run_lightnav.sh scripts/diagnose_window.py --sample 800 --tag "$TAG" --shard "$sh" \
        "${LARG[@]}" > "$LOG/shard_$i.log" 2>&1 &
      PIDS+=($!) ;;
    diag)
      CUDA_VISIBLE_DEVICES=$gpu ./run_lightnav.sh scripts/diagnose.py --split val_unseen --sample 1000 --seed 0 \
        --out "outputs/diag/val_unseen_${TAG}_s1000.jsonl" --shard "$sh" "${LARG[@]}" > "$LOG/shard_$i.log" 2>&1 &
      PIDS+=($!) ;;
    *) echo "unknown kind $KIND"; exit 1 ;;
  esac
done
for p in "${PIDS[@]}"; do wait "$p"; done

case $KIND in
  closed_loop) base=outputs/closed_loop/val_unseen_${TAG} ;;
  window)      base=outputs/diag/window_${TAG} ;;
  diag)        base=outputs/diag/val_unseen_${TAG}_s1000 ;;
esac
: > "$base.jsonl"
for i in $(seq 0 $((N - 1))); do cat "$base.shard${i}of${N}.jsonl" >> "$base.jsonl"; done
echo "merged $(wc -l < "$base.jsonl") rows → $base.jsonl"
