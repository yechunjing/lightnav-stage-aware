"""可视化一个分岔的生成结果：俯视图（A、B' 参考折线，专家位姿，t_f 与 v）+ t_f 处画面（两条参考轨迹与 apos 标签）。

  /home/ubuntu/miniforge3/envs/habitat/bin/python scripts/viz_fork.py --split val_unseen --a 280 --b 3391
"""

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa import expert as E                 # noqa: E402
from sa import habitat_utils as HU         # noqa: E402
from sa.paths import OUT                   # noqa: E402
from sa.rvq import RVQ                     # noqa: E402


def cell_center(pid):
    r, c = divmod(pid - 1, 48)
    return (c + 0.5) * E.W_IMG / 48, (r + 0.5) * E.H_IMG / 27


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val_unseen")
    ap.add_argument("--a", type=int, required=True)
    ap.add_argument("--b", type=int, required=True)
    a = ap.parse_args()
    root = OUT / "forks" / a.split
    rec = next(json.loads(l) for l in open(root / "forks.jsonl")
               if json.loads(l)["route_a"] == a.a and json.loads(l)["route_b"] == a.b)
    fr = np.load(root / rec["frames"])
    pose, rgb = fr["pose"], fr["rgb"]
    tf = rec["t_f"]
    pairs = [json.loads(l) for l in open(OUT / "pairs" / f"{a.split}.jsonl")]
    pr = next(p for p in pairs if p["pair_id"] == rec["pair_ids"][0])

    sim = HU.make_sim(rec["scene"], depth=False)
    ptsA, _ = HU.route_polyline(sim, pr["path_a"])
    v = ptsA[0] * 0 + np.array(pr["path_a"][rec["va"] - 1])
    tail, _ = HU.route_polyline(sim, [list(v)] + pr["path_b"][rec["vb"]:])
    h = float(pose[0, 1])
    mpp = 0.05
    tdv = sim.pathfinder.get_topdown_view(mpp, h)
    lb, ub = sim.pathfinder.get_bounds()
    sim.close()

    def to_px(xz):
        xz = np.atleast_2d(xz)
        return (xz[:, 0] - lb[0]) / mpp, (xz[:, 1] - lb[2]) / mpp

    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1, 1.45]})
    ax[0].imshow(tdv, cmap="Greys", alpha=0.35)
    ax[0].plot(*to_px(ptsA[:, [0, 2]]), "-", c="#2E63C8", lw=2, label="A")
    ax[0].plot(*to_px(tail[:, [0, 2]]), "-", c="#D1495B", lw=2, label="B' after v")
    ax[0].plot(*to_px(pose[:, [0, 2]]), ".", c="k", ms=3, label="expert poses")
    ax[0].plot(*to_px(pose[tf, [0, 2]]), "o", mfc="none", mec="#008696", ms=10, mew=2, label=f"t_f={tf}")
    ax[0].plot(*to_px(v[[0, 2]]), "*", c="#E8A33D", ms=14, label="v")
    allp = np.concatenate([ptsA[:, [0, 2]], tail[:, [0, 2]]])
    x0, y0 = to_px(allp.min(0) - 2); x1, y1 = to_px(allp.max(0) + 2)
    ax[0].set_xlim(x0[0], x1[0]); ax[0].set_ylim(y1[0], y0[0])
    ax[0].legend(fontsize=8, loc="best"); ax[0].set_xticks([]); ax[0].set_yticks([])
    ax[0].set_title(f"{rec['fork_id']}  angle {rec['angle']:.0f}°")

    ax[1].imshow(rgb[tf])
    rvq = RVQ()
    st = rec["steps"][tf]
    for key, col in (("a", "#2E63C8"), ("b", "#D1495B")):
        W = np.array(rec[f"w_{key}_tf"])
        D = rvq.decode(st[f"codes_{key}"])
        for traj, ls in ((W, "-"), (D, "--")):
            uv = [E.project_point(x, y, E.CAM_H) for x, y, _ in traj]
            uv = np.array([q for q in uv if q is not None])
            if len(uv):
                ax[1].plot(uv[:, 0], uv[:, 1], ls, c=col, lw=2)
        pid = st[f"apos_{key}"]
        if pid <= 1296:
            ax[1].plot(*cell_center(pid), "s", mfc="none", mec=col, ms=12, mew=2)
    ax[1].set_xlim(0, E.W_IMG); ax[1].set_ylim(E.H_IMG, 0); ax[1].axis("off")
    ax[1].set_title(f"t_f frame: reference (solid) / RVQ-decoded (dashed), apos squares; "
                    f"div={st['div']:.2f} m, codes A {st['codes_a']} B {st['codes_b']}", fontsize=8)
    fig.text(0.01, 0.01, "A: " + pr["instr_a"][:150] + "\nB: " + pr["instr_b"][:150], fontsize=8)
    out = OUT / "checks" / f"fork_{a.a}_{a.b}.png"
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(out, dpi=110)
    print("saved", out, "| t_f", tf, "t_v", rec["t_v"], "| steps", {k: st[k] for k in st if k != 's'})


if __name__ == "__main__":
    main()
