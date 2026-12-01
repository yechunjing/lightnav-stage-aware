"""汇总 diagnose_window.py：按到分岔节点 v 的距离、输入方式、后缀方向词类别统计绑定。

  python scripts/window_summary.py outputs/diag/window_base.jsonl [outputs/diag/window_full_coarse.jsonl ...]

后缀方向词类别（按 S_A、S_B 中是否出现 left / right）：
  opposite  一条只含 left、另一条只含 right
  one       只有一条含方向词
  none      其余（都不含，或都含 / 同向）
"""

import json
import re
import sys

import numpy as np

LEFT, RIGHT = re.compile(r"\bleft\b", re.I), re.compile(r"\bright\b", re.I)


def direction_class(sa, sb):
    da = (bool(LEFT.search(sa)), bool(RIGHT.search(sa)))
    db = (bool(LEFT.search(sb)), bool(RIGHT.search(sb)))
    if (da == (True, False) and db == (False, True)) or (da == (False, True) and db == (True, False)):
        return "opposite"
    if any(da) != any(db):
        return "one"
    return "none"


def coarse(res, br):
    return np.mean([res[f"apos_soft_{br}"], res[f"lp_g{br}"][2]])


def metrics(items):
    both, same, bplus = [], [], []
    for x in items:
        A, B = x["A"], x["B"]
        if "d_wa" not in A or "d_wa" not in B:
            continue
        ga, gb = A["d_wa"] < A["d_wb"], B["d_wb"] < B["d_wa"]
        both.append(ga and gb)
        same.append(ga != gb)
        bplus.append(coarse(A, "a") > coarse(A, "b") and coarse(B, "b") > coarse(B, "a"))
    if not both:
        return None
    return len(both), 100 * np.mean(both), 100 * np.mean(same), 100 * np.mean(bplus)


def bucket(d):
    return "≈1.2 m (t_f)" if d > 0.95 else ("≈0.75 m" if d > 0.5 else "≈0.3 m (v 附近)")


def main():
    for path in sys.argv[1:]:
        rows = [json.loads(l) for l in open(path)]
        print(f"\n######## {path}  ({len(rows)} pairs)")
        cls = {r["pair_id"]: direction_class(r["suffix_a"], r["suffix_b"]) for r in rows}
        cnt = {c: sum(v == c for v in cls.values()) for c in ("opposite", "one", "none")}
        print("后缀方向词类别：", cnt)
        print(f"{'位置':16s}{'输入':8s}{'类别':10s}{'n':>6s}{'贪婪双向正确%':>14s}{'同一分支%':>10s}{'Both+粗%':>10s}")
        for b in ("≈1.2 m (t_f)", "≈0.75 m", "≈0.3 m (v 附近)"):
            for key in ("full", "suffix"):
                for c in ("all", "opposite", "one", "none"):
                    items = [s[key] for r in rows for s in r["steps"]
                             if key in s and bucket(s["dist_v"]) == b and (c == "all" or cls[r["pair_id"]] == c)]
                    m = metrics(items)
                    if m:
                        print(f"{b:16s}{key:8s}{c:10s}{m[0]:6d}{m[1]:14.1f}{m[2]:10.1f}{m[3]:10.1f}")
            print()


if __name__ == "__main__":
    main()
