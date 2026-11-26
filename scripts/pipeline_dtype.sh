#!/usr/bin/env bash
# 等第 2 版流水线结束后，在本机做精度检查：先 bf16（应与已有结果几乎完全一致，验证脚本本身），再 fp16。
set -u
cd "$(dirname "$0")/.."
P=outputs/pipeline; LOG=$P/dtype.log
step() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
step "等待第 2 版流水线结束"
while pgrep -f "[p]ipeline_v2.sh" > /dev/null; do sleep 30; done
for d in bf16 fp16; do
  step "check_dtype $d"
  SA_DTYPE=$d ./run_lightnav.sh scripts/check_dtype.py --n 100 > $P/dtype_$d.log 2>&1 || step "$d failed rc=$?"
done
step "done → outputs/checks/dtype_{bf16,fp16}.json"
