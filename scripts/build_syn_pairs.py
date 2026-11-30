"""合并生成的后缀与判别结果，写出最终的合成配对 outputs/pairs/<名称>.jsonl（扩展版数据的第 4 步）。

  $LIGHTNAV_ENV/bin/python scripts/build_syn_pairs.py --raw train_syn_raw --judge qwen3vl8b_syn --out train_syn [--margin 1.0]

规则：
  - 后缀：两条分支都用 VLM 生成的后缀（suffix_gen*.jsonl），避免“人写 = A、生成 = B”的风格捷径；
  - 过滤：判别器（vlm_probe.py --suffix-file）对两条生成后缀都判对，且两种呈现顺序平均后的 logit 差 |score| ≥ margin；
  - instr_a = 前缀 + 生成的 A 后缀，instr_b = 前缀 + 生成的 B 后缀（前缀为 A 的真实指令在 v 之前的部分）。
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa import fgr2r as F          # noqa: E402
from sa.paths import OUT, PAIRS    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="train_syn_raw")
    ap.add_argument("--judge", default="qwen3vl8b_syn", help="vlm_probe.py 的 tag（outputs/diag/vlm_probe_<tag>*.jsonl）；none = 不过滤")
    ap.add_argument("--out", default="train_syn")
    ap.add_argument("--margin", type=float, default=1.0)
    a = ap.parse_args()

    gen = {}
    for f in glob.glob(str(OUT / "branches" / a.raw / "suffix_gen*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            gen[(r["fork_id"], r["side"])] = r
    judge = {}
    for f in ([] if a.judge == "none" else glob.glob(str(OUT / "diag" / f"vlm_probe_{a.judge}*.jsonl"))):
        for l in open(f):
            r = json.loads(l)
            judge[r["fork_id"]] = r
    stat = collections.Counter()
    keep = set()
    if a.judge == "none":                       # 不过滤：两条分支都有生成后缀、且 B 不是掉头
        keep = {fid for (fid, side), r in gen.items() if side == "b" and r["turn"] != "around" and (fid, "a") in gen}
    for fid, r in judge.items():
        if gen.get((fid, "b"), {}).get("turn") == "around":
            continue
        stat["judged"] += 1
        ok = r["both"] and abs(r["a"]["score_a"]) >= a.margin and abs(r["b"]["score_a"]) >= a.margin
        if ok:
            keep.add(fid)
    stat["kept_branches"] = len(keep)
    with open(PAIRS / f"{a.out}.jsonl", "w") as fo:
        for l in open(PAIRS / f"{a.raw}.jsonl"):
            p = json.loads(l)
            fid = str(p["route_b"])
            if fid not in keep:
                continue
            sa_, sb_ = gen[(fid, "a")]["suffix"], gen[(fid, "b")]["suffix"]
            p.update(split=a.out, suffix_a=sa_, suffix_b=sb_, instr_a=F.join(p["prefix"], sa_), instr_b=F.join(p["prefix"], sb_),
                     suffix_a_human=p["suffix_a"], turn_a=gen[(fid, "a")]["turn"], turn_b=gen[(fid, "b")]["turn"],
                     judge_score=[judge[fid]["a"]["score_a"], judge[fid]["b"]["score_a"]] if fid in judge else None)
            fo.write(json.dumps(p, ensure_ascii=False) + "\n")
            stat["pairs"] += 1
    print(json.dumps(dict(stat), indent=1))


if __name__ == "__main__":
    main()
