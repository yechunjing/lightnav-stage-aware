"""闭环结果对比：在所有模型都完成的相同分岔上成对比较（第一个 tag 为对照）。

  python scripts/closed_loop_compare.py base full_coarse window_coarse
"""

import json
import math
import sys

import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "outputs/closed_loop"


def load(tag):
    return {json.loads(l)["fork_id"]: json.loads(l) for l in open(ROOT / f"val_unseen_{tag}.jsonl")}


def metrics(rows):
    runs = [x for r in rows for x in r["runs"]]
    dec = [x for x in runs if x["entered"] is not None]
    return {
        "CFS 双向进入正确分支 %": 100 * np.mean([r["cfs"] for r in rows]),
        "单次进入正确分支 %": 100 * np.mean([x["correct"] for x in runs]),
        "已进入分支中走对 %": 100 * np.mean([x["correct"] for x in dec]),
        "两指令走同一分支 %": 100 * np.mean([r["runs"][0]["entered"] is not None
                                       and r["runs"][0]["entered"] == r["runs"][1]["entered"] for r in rows]),
        "分岔口停住 %": 100 * np.mean([x["stopped"] and x["entered"] is None for x in runs]),
        "PDR %": 100 * np.mean([x["premature"] for x in runs]),
    }


def main():
    tags = sys.argv[1:]
    data = {t: load(t) for t in tags}
    common = sorted(set.intersection(*[set(d) for d in data.values()]))
    print(f"{len(common)} 个所有模型都完成的分岔")
    ms = {t: metrics([data[t][k] for k in common]) for t in tags}
    print(f"{'':24s}" + "".join(f"{t:>16s}" for t in tags))
    for name in ms[tags[0]]:
        print(f"{name:24s}" + "".join(f"{ms[t][name]:16.1f}" for t in tags))
    ref = tags[0]
    for t in tags[1:]:
        up = sum(data[t][k]["cfs"] and not data[ref][k]["cfs"] for k in common)
        down = sum(data[ref][k]["cfs"] and not data[t][k]["cfs"] for k in common)
        z = (up - down) / math.sqrt(up + down) if up + down else 0.0
        print(f"CFS {t} vs {ref}: 变好 {up}，变差 {down}，McNemar z = {z:.2f}")


if __name__ == "__main__":
    main()
