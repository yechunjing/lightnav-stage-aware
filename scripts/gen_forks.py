"""阶段 1：为分岔配对生成导航历史与参考动作（在 habitat conda 环境中运行）。

  /home/ubuntu/miniforge3/envs/habitat/bin/python scripts/gen_forks.py --split val_unseen

对每个分岔（route_a, va, route_b, vb）：
  1. 路线 A 的参考折线 = 依次连接 A 各节点的导航网格测地线；B' = A 到分岔节点 v 为止 + v 之后依次连接 B 各节点的测地线。
  2. 专家（sa.expert，按 LightNav-0 实际输出标定）从 episode A 的起始位姿出发沿 A 行驶，得到逐决策步位姿；
     每个位姿处分别沿 A、B' 前推 10 步，得到参考局部轨迹 W^A_t、W^B_t。
  3. t_f = 两条参考轨迹任一航点相距超过 δ=0.5 m 的最早决策步（报告式 2-x）。
  4. 对 t ≤ t_f + EXTRA 的每一步给出标签：轨迹 token（RVQ 编码）、可行点 apos（前方 2.8 m 内最远的可见路线点）、
     两条指令各自的目标点 opos（episode 终点投影 + 深度遮挡判断）。
  5. 渲染路线 A 上 t ≤ max(t_f) + EXTRA 的 RGB 帧（480×270，与评测相机一致，无损保存）。

输出 outputs/forks/<split>/：
  frames/<route_a>.npz   rgb (T,270,480,3) uint8，pose (T,4) = [x, y, z, phi]
  forks.jsonl            每个分岔一行（见 record 字段）
  summary.json
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa import expert as E                 # noqa: E402
from sa import habitat_utils as HU         # noqa: E402
from sa.paths import OUT, PAIRS            # noqa: E402
from sa.rvq import RVQ                     # noqa: E402

DELTA = 0.5          # m，分岔判定阈值 δ
EXTRA = 5            # t_f 之后额外保留的决策步
MAX_STEPS = 600


def load_forks(split):
    forks = collections.OrderedDict()
    for line in open(PAIRS / f"{split}.jsonl"):
        r = json.loads(line)
        key = (r["route_a"], r["va"], r["route_b"], r["vb"])
        f = forks.setdefault(key, {
            "scene": r["scene"], "route_a": r["route_a"], "va": r["va"], "route_b": r["route_b"], "vb": r["vb"],
            "angle": r["angle"], "path_a": r["path_a"], "path_b": r["path_b"],
            "start_position": r["start_position"], "start_rotation": r["start_rotation"],
            "goal_a": r["goal_a"], "goal_b": r["goal_b"], "pair_ids": []})
        f["pair_ids"].append(r["pair_id"])
        for k in ("start_position", "start_rotation", "goal_a", "goal_b"):
            assert np.allclose(f[k], r[k], atol=1e-3), (key, k)
    return list(forks.values())


class Route:
    """一条参考折线及其节点弧长。"""

    def __init__(self, pts3: np.ndarray, node_idx: list[int]):
        self.pts3 = pts3
        seg = np.linalg.norm(np.diff(pts3[:, [0, 2]], axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.s_nodes = [float(cum[i]) for i in node_idx]
        self.node_idx = node_idx
        self.poly = E.Polyline(pts3[:, [0, 2]], pts3[:, 1])


def make_constrain(sim, route: Route):
    pf = sim.pathfinder

    def constrain(p_old, p_new, s):
        y = route.poly.height_at(s)
        r = pf.try_step(np.array([p_old[0], y, p_old[1]], dtype=np.float32),
                        np.array([p_new[0], y, p_new[1]], dtype=np.float32))
        r = np.asarray(r, dtype=float)
        return r[[0, 2]] if np.all(np.isfinite(r)) else p_new
    return constrain


def refs(route: Route, pose: E.Pose, constrain) -> np.ndarray:
    return E.local_traj(pose, E.rollout(route.poly, pose, E.HORIZON, constrain))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val_unseen")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条路线 A（调试用）")
    ap.add_argument("--routes", default="", help="逗号分隔的 route_a，只处理这些（调试用）")
    a = ap.parse_args()

    out = OUT / "forks" / a.split
    (out / "frames").mkdir(parents=True, exist_ok=True)
    forks = load_forks(a.split)
    by_scene = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in forks:
        by_scene[f["scene"]][f["route_a"]].append(f)
    only = {int(x) for x in a.routes.split(",") if x}
    rvq = RVQ()

    records, skipped, n_routes, t0 = [], collections.Counter(), 0, time.time()
    for scene, routes in by_scene.items():
        todo = [(ra, fs) for ra, fs in routes.items() if (not only or ra in only)]
        if not todo:
            continue
        if a.limit and n_routes >= a.limit:
            break
        sim = HU.make_sim(scene, depth=True)
        for ra, fs in todo:
            if a.limit and n_routes >= a.limit:
                break
            n_routes += 1
            f0 = fs[0]
            ptsA, idxA = HU.route_polyline(sim, f0["path_a"])
            A = Route(ptsA, idxA)
            consA = make_constrain(sim, A)

            # 每个分岔的 B'：A 到 v 为止 + v 之后的 B 节点
            Bs = []
            for f in fs:
                head = ptsA[: idxA[f["va"] - 1] + 1]
                tail, tidx = HU.route_polyline(sim, [list(ptsA[idxA[f["va"] - 1]])] + f["path_b"][f["vb"]:])
                pts = np.concatenate([head, tail[1:]])
                B = Route(pts, idxA[: f["va"]] + [len(head) - 1 + i for i in tidx[1:]])
                Bs.append((B, make_constrain(sim, B)))
            s_v = [A.s_nodes[f["va"] - 1] for f in fs]

            # 专家沿 A 行驶；逐步计算两条参考轨迹，直到所有分岔都确定 t_f 并多走 EXTRA 步
            pose = E.Pose(np.array([f0["start_position"][0], f0["start_position"][2]]),
                          HU.phi_from_quat_xyzw(f0["start_rotation"]), 0.0)
            poses, WA = [], []
            WB = [[] for _ in fs]
            sB = [0.0 for _ in fs]
            tf = [None for _ in fs]
            tv = [None for _ in fs]
            while len(poses) < MAX_STEPS:
                t = len(poses)
                poses.append(pose)
                WA.append(refs(A, pose, consA))
                for j, (B, consB) in enumerate(Bs):
                    if tv[j] is None and pose.s >= s_v[j]:
                        tv[j] = t
                    if tf[j] is not None and t > tf[j] + EXTRA:
                        continue
                    sB[j] = pose.s if pose.s <= s_v[j] else B.poly.project(pose.p, sB[j], back=0.3, ahead=1.0)
                    WB[j].append(refs(B, E.Pose(pose.p, pose.phi, sB[j]), consB))
                    div = np.linalg.norm(WA[t][:, :2] - WB[j][t][:, :2], axis=1).max()
                    if tf[j] is None and div > DELTA:
                        tf[j] = t
                done = all(tv[j] is not None and ((tf[j] is not None and t >= tf[j] + EXTRA) or t > tv[j] + 20)
                           for j in range(len(fs)))
                if done or A.poly.length - pose.s < E.STEP * 0.5:
                    break
                pose = E.step(A.poly, pose, consA)

            n_frames = 1 + max([tf[j] + EXTRA for j in range(len(fs)) if tf[j] is not None] + [0])
            n_frames = min(n_frames, len(poses))
            rgb, pose_arr, floor = [], [], []
            depth = []
            for t in range(n_frames):
                p = poses[t]
                y = HU.floor_y(sim, p.p[0], p.p[1], A.poly.height_at(p.s))
                obs = HU.render(sim, [p.p[0], y, p.p[1]], HU.quat_from_phi(p.phi))
                rgb.append(obs["rgb"]); depth.append(obs["depth"])
                pose_arr.append([p.p[0], y, p.p[1], p.phi]); floor.append(y)
            np.savez_compressed(out / "frames" / f"{ra}.npz", rgb=np.stack(rgb), pose=np.array(pose_arr))

            for j, f in enumerate(fs):
                if tf[j] is None:
                    skipped["no_divergence"] += 1
                    continue
                if tf[j] + EXTRA >= n_frames:
                    skipped["route_ended"] += 1
                    continue
                B = Bs[j][0]
                steps = []
                for t in range(tf[j] + EXTRA + 1):
                    p = poses[t]
                    cA, eA = rvq.encode(WA[t])
                    cB, eB = rvq.encode(WB[j][t]) if t >= tf[j] - 15 else (cA, eA)
                    pB = E.Pose(p.p, p.phi, p.s if p.s <= s_v[j] else B.poly.project(p.p, s_v[j], 0.3, 3.0))
                    steps.append({
                        "s": round(p.s, 3),
                        "div": round(float(np.linalg.norm(WA[t][:, :2] - WB[j][t][:, :2], axis=1).max()), 3),
                        "codes_a": list(cA), "cost_a": round(eA, 4), "apos_a": E.apos_label(A.poly, p, floor[t], depth[t]),
                        "codes_b": list(cB), "cost_b": round(eB, 4), "apos_b": E.apos_label(B.poly, pB, floor[t], depth[t]),
                        "opos_a": E.opos_label(p.p, p.phi, floor[t], f["goal_a"], depth[t]),
                        "opos_b": E.opos_label(p.p, p.phi, floor[t], f["goal_b"], depth[t]),
                    })
                records.append({
                    "fork_id": f"{a.split}-{f['route_a']}-{f['va']}-{f['route_b']}-{f['vb']}",
                    "scene": scene, "route_a": f["route_a"], "va": f["va"], "route_b": f["route_b"], "vb": f["vb"],
                    "angle": f["angle"], "pair_ids": f["pair_ids"], "goal_a": f["goal_a"], "goal_b": f["goal_b"],
                    "s_v": round(s_v[j], 3), "t_v": tv[j], "t_f": tf[j], "frames": f"frames/{ra}.npz",
                    "w_a_tf": np.round(WA[tf[j]], 4).tolist(), "w_b_tf": np.round(WB[j][tf[j]], 4).tolist(),
                    "steps": steps,
                })
            print(f"[{n_routes}] {scene.split('/')[1]} route {ra}: {len(fs)} forks, t_f={tf}, t_v={tv}, "
                  f"frames={n_frames}  ({time.time() - t0:.0f}s)", flush=True)
        sim.close()

    with open(out / "forks.jsonl", "w") as fo:
        for r in records:
            fo.write(json.dumps(r) + "\n")
    tfs = np.array([r["t_f"] for r in records])
    gap = np.array([r["t_v"] - r["t_f"] for r in records if r["t_v"] is not None])
    at = [r["steps"][r["t_f"]] for r in records]
    summary = {
        "forks": len(records), "routes_a": n_routes, "skipped": dict(skipped),
        "pairs": int(sum(len(r["pair_ids"]) for r in records)),
        "t_f": {"median": float(np.median(tfs)), "p10": float(np.percentile(tfs, 10)), "p90": float(np.percentile(tfs, 90))},
        "t_v_minus_t_f": {"median": float(np.median(gap)), "p10": float(np.percentile(gap, 10)), "p90": float(np.percentile(gap, 90))},
        "at_t_f": {
            "codes_differ": float(np.mean([s["codes_a"] != s["codes_b"] for s in at])),
            "apos_differ": float(np.mean([s["apos_a"] != s["apos_b"] for s in at])),
            "encode_cost_median": float(np.median([s["cost_a"] for s in at] + [s["cost_b"] for s in at])),
            "opos_a_visible": float(np.mean([s["opos_a"] > 0 for s in at])),
            "opos_b_visible": float(np.mean([s["opos_b"] > 0 for s in at])),
        },
        "frames_total": int(sum(np.load(out / "frames" / f"{ra}.npz")["pose"].shape[0]
                                for ra in {r["route_a"] for r in records})),
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
