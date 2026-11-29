"""汇总 closed_loop.py --to-goal 的结果（从 t_f − 5 执行到策略停止，按 R2R 口径判定），在所有 tag 共有的分岔上成对比较。

  python scripts/goal_compare.py base_v100 v3_v100 v4a [--split val_unseen]
同一 tag 的分片文件（val_unseen_goal_<tag>.shard{i}of{n}.jsonl）自动合并。主指标为“可区分分岔上的配对可区分成功”：
两条指令都停在自己终点 3 m（测地线）内，且离另一条指令的终点 ≥ 3 m；可区分分岔 = 专家（closed_loop.py --policy expert
--to-goal --tag expert）能做到可区分成功的分岔（约 86%；其余分岔两个终点相距 < 3 m，同一个停止位置可同时满足两条指令）。
另按 v 之后较短一支的长度分层（78% 的分岔较短一支 < 3 m，此时“停在 v 附近”本身就可能是成功）。
"""

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa.paths import OUT                       # noqa: E402
from sa.routes import load_routes, path_length  # noqa: E402

ROOT = OUT / "closed_loop"


def load(split, tag):
    files = sorted(glob.glob(str(ROOT / f"{split}_goal_{tag}.jsonl")) +
                   glob.glob(str(ROOT / f"{split}_goal_{tag}.shard*of*.jsonl")))
    rows = {}
    for f in files:
        for l in open(f):
            r = json.loads(l)
            rows[r["fork_id"]] = r
    return rows


def metrics(rows):
    runs = [x for r in rows for x in r["runs"]]
    return {
        "配对可区分成功 %": 100 * np.mean([r["pair_disc"] for r in rows]),
        "配对成功 %": 100 * np.mean([r["pair_success"] for r in rows]),
        "单次成功 %": 100 * np.mean([x["success"] for x in runs]),
        "单次可区分成功 %": 100 * np.mean([x["disc_success"] for x in runs]),
        "单次途中到过终点 %": 100 * np.mean([x["oracle"] for x in runs]),
        "CFS（进入分支）%": 100 * np.mean([r["cfs"] for r in rows]),
        "两指令走同一分支 %": 100 * np.mean([r["runs"][0]["entered"] is not None
                                       and r["runs"][0]["entered"] == r["runs"][1]["entered"] for r in rows]),
        "未进分支即停 %": 100 * np.mean([x["stopped"] and x["entered"] is None for x in runs]),
        "走满步数上限 %": 100 * np.mean([x["hit_cap"] for x in runs]),
        "PDR %": 100 * np.mean([x["premature"] for x in runs]),
        "平均步数": np.mean([x["steps"] for x in runs]),
        "停止时离终点 m（中位）": np.median([x["d_goal_own"] for x in runs]),
    }


def mcnemar(a, b, key, ks):
    up = sum(a[k][key] and not b[k][key] for k in ks)
    down = sum(b[k][key] and not a[k][key] for k in ks)
    return up, down, (up - down) / math.sqrt(up + down) if up + down else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--split", default="val_unseen")
    a = ap.parse_args()
    data = {t: load(a.split, t) for t in a.tags}
    for t, d in data.items():
        if not d:
            sys.exit(f"没有 {t} 的结果")
    common = sorted(set.intersection(*[set(d) for d in data.values()]))

    routes = load_routes(a.split)
    forks = {json.loads(l)["fork_id"]: json.loads(l) for l in open(OUT / "forks" / a.split / "forks.jsonl")}

    def after(tid, v):
        p = routes[tid].path
        return path_length(p, len(p)) - path_length(p, v)

    short = {k: min(after(forks[k]["route_a"], forks[k]["va"]), after(forks[k]["route_b"], forks[k]["vb"])) for k in common}
    expert = load(a.split, "expert")
    subsets = [("全部", common)]
    if expert:
        subsets.append(("可区分分岔（主口径）", [k for k in common if k in expert and expert[k]["pair_disc"]]))
    subsets += [("两支都 ≥ 3 m", [k for k in common if short[k] >= 3]),
                ("较短一支 < 3 m", [k for k in common if short[k] < 3])]
    for name, ks in subsets:
        if not ks:
            continue
        print(f"\n==== {name}：{len(ks)} 个所有 tag 都完成的分岔")
        ms = {t: metrics([data[t][k] for k in ks]) for t in a.tags}
        print(f"{'':24s}" + "".join(f"{t:>14s}" for t in a.tags))
        for key in ms[a.tags[0]]:
            print(f"{key:24s}" + "".join(f"{ms[t][key]:14.1f}" if "m（" not in key else f"{ms[t][key]:14.2f}"
                                         for t in a.tags))
        for i, t in enumerate(a.tags):
            for ref in a.tags[:i]:
                u1, d1, z1 = mcnemar(data[t], data[ref], "pair_disc", ks)
                u2, d2, z2 = mcnemar(data[t], data[ref], "pair_success", ks)
                print(f"  {t} vs {ref}: 可区分 +{u1}/−{d1} z = {z1:.2f}；配对成功 +{u2}/−{d2} z = {z2:.2f}")


if __name__ == "__main__":
    main()
