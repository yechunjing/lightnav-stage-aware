"""渲染分岔两条分支的画面（habitat 环境），供 VLM 探针 / 判别器使用。

  $HABITAT_PY scripts/render_branches.py --split val_unseen [--limit N] [--k 8]
  $HABITAT_PY scripts/render_branches.py --pairs train_syn_raw [--shard i/n]     # 合成分岔（mine_branches.py）

对 closed_loop.select_cases 的每个分岔（val-unseen 为 651 个），从路线 A 第 t_f − 5 步的位姿出发，
专家（与 gen_forks.py 相同，导航网格滑动约束）分别沿两条分支的参考折线走到终点；
每条分支取 K 帧：从离 v 还有 1 m 处到终点均匀取样（包含“在路口转向”的画面）。

--pairs 模式：读 outputs/pairs/<名称>.jsonl，每个分支（route_b）渲染一次；合成分岔没有历史帧，
出发位姿取路线 A 上离 v 还有 START_BEFORE_V 米处、朝向沿折线切线。输出到 outputs/branches/<名称>/（npz 以 route_b 命名）。

输出 outputs/branches/<split>/：
  <fork_id>.npz   cur (270,480,3)：出发时的画面；a / b (K,270,480,3)：沿分支 A / B 的画面
  branches.jsonl  每个分岔一行：fork_id、pair_id、两分支在 v 之后的长度、两终点、专家步数
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from closed_loop import select_cases       # noqa: E402
from sa import expert as E                 # noqa: E402
from sa import habitat_utils as HU         # noqa: E402
from sa import shard as SH                 # noqa: E402
from sa.paths import OUT, PAIRS            # noqa: E402

PRE_V = 1.0       # m：从离 v 还有 PRE_V 处开始取帧
START_BEFORE_V = 2.0   # m：--pairs 模式的出发点
MAX_STEPS = 400


class _Route:
    def __init__(self, poly):
        self.poly = poly


def make_constrain(sim, poly):
    pf = sim.pathfinder

    def constrain(p_old, p_new, s):
        y = poly.height_at(s)
        r = pf.try_step(np.array([p_old[0], y, p_old[1]], dtype=np.float32),
                        np.array([p_new[0], y, p_new[1]], dtype=np.float32))
        r = np.asarray(r, dtype=float)
        return r[[0, 2]] if np.all(np.isfinite(r)) else p_new
    return constrain


def follow(sim, poly, start_xz, phi, s_v, k):
    """专家沿 poly 从 start 走到终点，返回 K 帧（从 s_v − PRE_V 到终点均匀取）与步数。"""
    q = np.asarray(start_xz, dtype=float)
    s0 = float(np.argmin([np.linalg.norm(poly.at(s) - q) for s in np.arange(0, poly.length, 0.05)]) * 0.05)
    pose = E.Pose(q, phi, s0)
    cons = make_constrain(sim, poly)
    poses = [pose]
    while poly.length - pose.s >= E.STEP * 0.5 and len(poses) < MAX_STEPS:
        pose = E.step(poly, pose, cons)
        poses.append(pose)
    cand = [p for p in poses if p.s >= s_v - PRE_V] or poses[-1:]
    idx = np.unique(np.round(np.linspace(0, len(cand) - 1, k)).astype(int))
    idx = np.concatenate([idx, np.full(k - len(idx), idx[-1])]) if len(idx) < k else idx
    frames = []
    for i in idx:
        p = cand[i]
        y = HU.floor_y(sim, p.p[0], p.p[1], poly.height_at(p.s))
        frames.append(HU.render(sim, [p.p[0], y, p.p[1]], HU.quat_from_phi(p.phi))["rgb"][..., :3])
    return np.stack(frames), len(poses) - 1


def pair_cases(name):
    """--pairs 模式：每个分支（route_b）一项，(分岔信息, 第一个配对, 该分支的全部 pair_id)。"""
    by = {}
    for l in open(PAIRS / f"{name}.jsonl"):
        r = json.loads(l)
        if r["route_b"] not in by:
            f = {"fork_id": str(r["route_b"]), "scene": r["scene"], "va": r["va"], "vb": r["vb"],
                 "goal_a": r["goal_a"], "goal_b": r["goal_b"], "route_a": r["route_a"], "pair_ids": []}
            by[r["route_b"]] = (f, r)
        by[r["route_b"]][0]["pair_ids"].append(r["pair_id"])
    return sorted(by.values(), key=lambda x: (x[0]["scene"], x[0]["fork_id"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val_unseen")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--delta", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="")
    ap.add_argument("--pairs", default="", help="合成分岔的配对文件名（outputs/pairs/<名称>.jsonl）")
    a = ap.parse_args()

    cases = pair_cases(a.pairs) if a.pairs else select_cases(a.split)
    if a.limit:
        cases = cases[: a.limit]
    cases = SH.take(cases, a.shard)
    out = OUT / "branches" / (a.pairs or a.split)
    out.mkdir(parents=True, exist_ok=True)
    jl = out / f"branches{SH.suffix(a.shard)}.jsonl"
    done = {json.loads(l)["fork_id"] for l in open(jl)} if jl.exists() else set()
    print(f"{len(cases)} cases, {len(done)} done", flush=True)
    cur_scene, sim, t0 = None, None, time.time()
    with open(jl, "a") as fo:
        for n, (f, pair) in enumerate(cases):
            if f["fork_id"] in done:
                continue
            if f["scene"] != cur_scene:
                if sim is not None:
                    sim.close()
                sim = HU.make_sim(f["scene"], depth=False)
                cur_scene = f["scene"]
            ptsA, idxA = HU.route_polyline(sim, pair["path_a"])
            shared = ptsA[: idxA[f["va"] - 1] + 1]
            v = ptsA[idxA[f["va"] - 1]]
            tail, _ = HU.route_polyline(sim, [list(v)] + pair["path_b"][f["vb"]:])
            ptsB = np.concatenate([shared, tail[1:]])
            polys = {"a": E.Polyline(ptsA[:, [0, 2]], ptsA[:, 1]), "b": E.Polyline(ptsB[:, [0, 2]], ptsB[:, 1])}
            s_v = E.Polyline(shared[:, [0, 2]], shared[:, 1]).length if len(shared) > 1 else 0.0
            if a.pairs:                                   # 出发点：A 上离 v 还有 START_BEFORE_V 米，朝向沿切线
                s0 = max(s_v - START_BEFORE_V, 0.0)
                p0, p1 = polys["a"].at(s0), polys["a"].at(min(s0 + 0.3, polys["a"].length))
                phi = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
                x, z = p0
                y = HU.floor_y(sim, x, z, polys["a"].height_at(s0))
            else:
                x, y, z, phi = np.load(OUT / "forks" / a.split / f["frames"])["pose"][max(f["t_f"] - a.delta, 0)]
            cur = HU.render(sim, [x, y, z], HU.quat_from_phi(phi))["rgb"][..., :3]
            fa, na = follow(sim, polys["a"], [x, z], phi, s_v, a.k)
            fb, nb = follow(sim, polys["b"], [x, z], phi, s_v, a.k)
            np.savez_compressed(out / f"{f['fork_id']}.npz", cur=cur, a=fa, b=fb)
            fo.write(json.dumps({"fork_id": f["fork_id"], "pair_id": pair["pair_id"], "pair_ids": f.get("pair_ids", [pair["pair_id"]]),
                                 "len_after_v": {"a": round(polys["a"].length - s_v, 3), "b": round(polys["b"].length - s_v, 3)},
                                 "goal_a": f["goal_a"], "goal_b": f["goal_b"], "expert_steps": {"a": na, "b": nb}}) + "\n")
            fo.flush()
            if n % 50 == 0:
                print(f"[{n + 1}/{len(cases)}] {f['fork_id']}  {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
