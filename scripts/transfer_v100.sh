#!/usr/bin/env bash
# 经 Mac 反向隧道把数据传到 V100（ssh 主机别名 v100）。rsync 断点续传，隧道断开后每分钟重试，最多 12 小时。
set -u
L=/home/ubuntu/z_move/zhongqi/zhongqi_chunjing/LightNav-0/data
S=/home/ubuntu/z_move/zhongqi/zhongqi_chunjing/stage_aware/outputs
R=projects/lightnav
log() { echo "[$(date '+%F %T')] $*"; }
retry() {   # retry <名称> <rsync 参数...>
  local name=$1; shift
  for i in $(seq 1 720); do
    if rsync -a --partial --timeout=120 -e "ssh -o BatchMode=yes -o ConnectTimeout=20" "$@"; then log "$name 完成"; return 0; fi
    log "$name 第 $i 次中断（隧道可能断开），60 秒后重试"; sleep 60
  done
  log "$name 放弃"; return 1
}
ssh -o BatchMode=yes v100 "mkdir -p $R/LightNav-0/data/datasets $R/LightNav-0/data/scene_datasets/mp3d $R/stage_aware/outputs"
log "1/3 R2R-CE + FGR2R 数据集"
retry datasets --exclude='*.zip' $L/datasets/R2R_VLNCE_v1-3_preprocessed $L/datasets/FGR2R v100:$R/LightNav-0/data/datasets/
log "2/3 已有诊断与闭环结果（对照用）"
retry results $S/diag $S/closed_loop v100:$R/stage_aware/outputs/
log "3a/3 MP3D：先传 val_unseen 的场景（验证与评测只需要这些）"
VAL=$(cd /home/ubuntu/z_move/zhongqi/zhongqi_chunjing/stage_aware && /home/ubuntu/miniforge3/bin/python -c "
import json; print(' '.join(sorted({json.loads(l)['scene'].split('/')[1] for l in open('outputs/pairs/val_unseen.jsonl')})))")
INC=(); for s in $VAL; do INC+=(--include="$s/" --include="$s/*.glb" --include="$s/*.navmesh"); done
retry mp3d_val "${INC[@]}" --exclude='*' $L/scene_datasets/mp3d/ v100:$R/LightNav-0/data/scene_datasets/mp3d/
ssh -o BatchMode=yes v100 "touch $R/LightNav-0/data/scene_datasets/mp3d/.val_unseen_ready"
log "3b/3 MP3D：其余场景（训练用）"
retry mp3d --include='*/' --include='*.glb' --include='*.navmesh' --exclude='*' --prune-empty-dirs \
  $L/scene_datasets/mp3d/ v100:$R/LightNav-0/data/scene_datasets/mp3d/
ssh -o BatchMode=yes v100 "du -sh $R/LightNav-0/data/datasets/* $R/LightNav-0/data/scene_datasets/mp3d; ls $R/LightNav-0/data/scene_datasets/mp3d | wc -l"
log "all done"
