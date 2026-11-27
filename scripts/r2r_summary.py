"""汇总 eval_r2r.py 的结果：SR / SPL / NE / OS / nDTW，在所有 tag 共有的 episode 上成对比较（第一个 tag 为对照）。

  python scripts/r2r_summary.py base v3_v100 [--split val_unseen]
同一 tag 的多个分片文件（*.shard{i}of{n}.jsonl）会自动合并。
"""

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "outputs/r2r"


def load(split, tag):
    files = sorted(glob.glob(str(ROOT / f"{split}_{tag}.jsonl")) + glob.glob(str(ROOT / f"{split}_{tag}.shard*of*.jsonl")))
    rows = {}
    for f in files:
        for l in open(f):
            r = json.loads(l)
            rows[r["episode_id"]] = r
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--split", default="val_unseen")
    a = ap.parse_args()
    data = {t: load(a.split, t) for t in a.tags}
    common = sorted(set.intersection(*[set(d) for d in data.values()]))
    print(f"{len(common)} 个所有 tag 都完成的 episode")
    keys = [("SR %", lambda r: 100 * r["success"]), ("SPL %", lambda r: 100 * r["spl"]), ("NE m", lambda r: r["ne"]),
            ("OS %", lambda r: 100 * r["oracle_success"]), ("nDTW %", lambda r: 100 * r["ndtw"]),
            ("平均步数", lambda r: r["steps"]), ("主动停止 %", lambda r: 100 * r["stopped_by_model"])]
    print(f"{'':12s}" + "".join(f"{t:>16s}" for t in a.tags))
    for name, fn in keys:
        print(f"{name:12s}" + "".join(f"{np.mean([fn(data[t][e]) for e in common]):16.2f}" for t in a.tags))
    ref = a.tags[0]
    for t in a.tags[1:]:
        up = sum(data[t][e]["success"] and not data[ref][e]["success"] for e in common)
        down = sum(data[ref][e]["success"] and not data[t][e]["success"] for e in common)
        z = (up - down) / math.sqrt(up + down) if up + down else 0.0
        print(f"成功 {t} vs {ref}: 变好 {up}，变差 {down}，McNemar z = {z:.2f}")


if __name__ == "__main__":
    main()
