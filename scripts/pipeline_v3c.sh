#!/usr/bin/env bash
# 第 3 版的按位置约束解码复评（第 3 版约 1% 的步把 act_l2 放到 act_l0 的位置，被当作停止）。
#   0 等第 3 版流水线结束 → 1 验证约束对第 2 版是空操作（100 对，贪婪输出应逐 token 相同）
#   → 2 第 3 版窗口诊断（约束）→ 3 第 3 版闭环（约束）→ 4 五方对比
set -u
cd "$(dirname "$0")/.."
P=outputs/pipeline; LOG=$P/v3c.log
HAB=/home/ubuntu/miniforge3/envs/habitat/bin/python
PY=/home/ubuntu/miniforge3/bin/python
SPID=""
step() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
stop_server() { if [ -n "$SPID" ]; then kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; SPID=""; fi; }
trap stop_server EXIT
V2=outputs/train/window_coarse/lora_1200.pt
V3=outputs/train/window_sftfull/lora_1200.pt

step "等待第 3 版流水线结束"
while pgrep -f "[p]ipeline_v3.sh" > /dev/null; do sleep 30; done

step "1/4 约束解码对第 2 版是否为空操作（800 对中的第 1/8 分片）"
rm -f outputs/diag/window_noopcheck_v2.shard0of8.jsonl
./run_lightnav.sh scripts/diagnose_window.py --sample 800 --shard 0/8 --tag noopcheck_v2 --lora $V2 --constrained \
  > $P/v3c_noop.log 2>&1 || step "noop check failed rc=$?"
$PY - >> "$LOG" 2>&1 <<'PY'
import json
new = {json.loads(l)["pair_id"]: json.loads(l) for l in open("outputs/diag/window_noopcheck_v2.shard0of8.jsonl")}
old = {json.loads(l)["pair_id"]: json.loads(l) for l in open("outputs/diag/window_window_coarse.jsonl")}
same = tot = 0
for pid, r in new.items():
    for s_new, s_old in zip(r["steps"], old[pid]["steps"]):
        for key in ("full", "suffix"):
            for side in ("A", "B"):
                tot += 1; same += s_new[key][side]["greedy"] == s_old[key][side]["greedy"]
print(f"    第 2 版：约束解码与并集白名单的贪婪输出逐 token 相同 {same}/{tot}")
PY

step "2/4 第 3 版窗口诊断（约束解码）"
./run_lightnav.sh scripts/diagnose_window.py --sample 800 --tag window_sftfull_c --lora $V3 --constrained \
  > $P/window_window_sftfull_c.log 2>&1 || step "window diag failed rc=$?"
$PY scripts/window_summary.py outputs/diag/window_base.jsonl outputs/diag/window_window_coarse.jsonl \
  outputs/diag/window_window_sftfull.jsonl outputs/diag/window_window_sftfull_c.jsonl > $P/window_summary_v3c.txt 2>&1

step "3/4 第 3 版闭环（约束解码）"
./run_lightnav.sh scripts/policy_server.py --port 6115 --lora $V3 --constrained > $P/server_6115.log 2>&1 &
SPID=$!
for _ in $(seq 1 200); do grep -q "ready on" $P/server_6115.log && break; sleep 3; done
$HAB scripts/closed_loop.py --split val_unseen --policy server --port 6115 --tag window_sftfull_c \
  > $P/closed_loop_window_sftfull_c.log 2>&1 || step "closed loop failed rc=$?"
stop_server

step "4/4 汇总"
$PY scripts/closed_loop_compare.py base full_coarse window_coarse window_sftfull window_sftfull_c > $P/closed_loop_compare_v3c.txt 2>&1
step "done → $P/closed_loop_compare_v3c.txt, $P/window_summary_v3c.txt"
