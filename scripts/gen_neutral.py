"""中性历史：沿共享路段直行到分岔节点 v（不向任一分支转），用于测量“越靠近 v 绑定是否越好”。

  /home/ubuntu/miniforge3/envs/habitat/bin/python scripts/gen_neutral.py --split val_unseen

gen_forks.py 的历史沿路线 A 行驶，t_f 之后约 4 步专家就开始向 A 转（纯追踪前视 0.6 m），
越靠近 v 的画面越偏向 A，不适合比较两条指令。这里专家跟随“共享路段 + 沿最后一段方向直线延长”的折线，
到达 v 即停止；每一步仍分别沿 A、B' 前推 10 步得到 G_A、G_B。

输出 outputs/forks/<split>_neutral/：
  frames/<route_a>_<va>.npz   rgb (T,270,480,3)，pose (T,4)
  forks.jsonl                 每个分岔一行；steps 从 t_first = max(t_f − 3, 0) 到 t_v，
                              每步含 dist_v（到 v 的剩余弧长）、div、两分支标签与参考轨迹 w_a / w_b
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_forks as G                       # noqa: E402
from sa import expert as E                  # noqa: E402
from sa import habitat_utils as HU          # noqa: E402
from sa.paths import OUT                    # noqa: E402
from sa.rvq import RVQ                      # noqa: E402

MAX_STEPS = 600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val_unseen")
    ap.add_argument("--all-steps", action="store_true",
                    help="保存第 0 步起的全部标签（训练用：共同阶段一致性也取自同一套历史）；w_a / w_b 仍只存 t ≥ t_f − 3")
    ap.add_argument("--shard", default="", help="i/n：按场景分片（输出 forks.shard{i}of{n}.jsonl，之后合并为 forks.jsonl）")
    a = ap.parse_args()
    from sa import shard as SH
    out = OUT / "forks" / f"{a.split}_neutral"
    (out / "frames").mkdir(parents=True, exist_ok=True)
    forks = G.load_forks(a.split)
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in forks:
        groups[f["scene"]][(f["route_a"], f["va"])].append(f)
    rvq = RVQ()
    records, skipped, t0 = [], collections.Counter(), time.time()

    for scene in SH.take(sorted(groups), a.shard):
        gs = groups[scene]
        sim = HU.make_sim(scene, depth=True)
        for (ra, va), fs in gs.items():
            f0 = fs[0]
            ptsA, idxA = HU.route_polyline(sim, f0["path_a"])
            A = G.Route(ptsA, idxA)
            consA = G.make_constrain(sim, A)
            s_v = A.s_nodes[va - 1]
            # 中性折线：共享路段 + 沿进入 v 的方向（取 v 前 0.5 m 处到 v）直线延长 3 m
            shared = ptsA[: idxA[va - 1] + 1]
            back = A.poly.at(max(s_v - 0.5, 0.0))
            d = np.array([shared[-1][0] - back[0], shared[-1][2] - back[1]])
            d = d / max(np.linalg.norm(d), 1e-6)
            ext = shared[-1] + np.array([3.0 * d[0], 0.0, 3.0 * d[1]])
            N = G.Route(np.vstack([shared, ext]), [0, len(shared) - 1])
            consN = G.make_constrain(sim, N)
            Bs = []
            for f in fs:
                tail, tidx = HU.route_polyline(sim, [list(ptsA[idxA[va - 1]])] + f["path_b"][f["vb"]:])
                Bs.append(G.Route(np.concatenate([shared, tail[1:]]), [0]))
            consBs = [G.make_constrain(sim, B) for B in Bs]

            pose = E.Pose(np.array([f0["start_position"][0], f0["start_position"][2]]),
                          HU.phi_from_quat_xyzw(f0["start_rotation"]), 0.0)
            poses = []
            while len(poses) < MAX_STEPS:
                poses.append(pose)
                if pose.s >= s_v - 0.075:
                    break
                pose = E.step(N.poly, pose, consN)
            t_v = len(poses) - 1

            WA = [G.refs(A, p, consA) for p in poses]
            WB = [[G.refs(B, p, cb) for p in poses] for B, cb in zip(Bs, consBs)]
            tf = []
            for j in range(len(fs)):
                div = [float(np.linalg.norm(WA[t][:, :2] - WB[j][t][:, :2], axis=1).max()) for t in range(len(poses))]
                tf.append(next((t for t, x in enumerate(div) if x > G.DELTA), None))

            rgb, depth, pose_arr, floor = [], [], [], []
            for p in poses:
                y = HU.floor_y(sim, p.p[0], p.p[1], A.poly.height_at(p.s))
                obs = HU.render(sim, [p.p[0], y, p.p[1]], HU.quat_from_phi(p.phi))
                rgb.append(obs["rgb"]); depth.append(obs["depth"])
                pose_arr.append([p.p[0], y, p.p[1], p.phi]); floor.append(y)
            name = f"{ra}_{va}.npz"
            np.savez_compressed(out / "frames" / name, rgb=np.stack(rgb), pose=np.array(pose_arr))

            for j, f in enumerate(fs):
                if tf[j] is None:
                    skipped["no_divergence_before_v"] += 1
                    continue
                t_first = 0 if a.all_steps else max(tf[j] - 3, 0)
                t_w = max(tf[j] - 3, 0)
                steps = []
                for t in range(t_first, t_v + 1):
                    p = poses[t]
                    cA, eA = rvq.encode(WA[t])
                    cB, eB = (cA, eA) if np.allclose(WA[t], WB[j][t], atol=1e-6) else rvq.encode(WB[j][t])
                    steps.append({
                        "t": t, "dist_v": round(s_v - p.s, 3),
                        "div": round(float(np.linalg.norm(WA[t][:, :2] - WB[j][t][:, :2], axis=1).max()), 3),
                        "codes_a": list(cA), "apos_a": E.apos_label(A.poly, p, floor[t], depth[t]),
                        "codes_b": list(cB), "apos_b": E.apos_label(Bs[j].poly, p, floor[t], depth[t]),
                        "opos_a": E.opos_label(p.p, p.phi, floor[t], f["goal_a"], depth[t]),
                        "opos_b": E.opos_label(p.p, p.phi, floor[t], f["goal_b"], depth[t]),
                    })
                    if t >= t_w:
                        steps[-1]["w_a"] = np.round(WA[t], 4).tolist()
                        steps[-1]["w_b"] = np.round(WB[j][t], 4).tolist()
                records.append({
                    "fork_id": f"{a.split}-{f['route_a']}-{f['va']}-{f['route_b']}-{f['vb']}",
                    "scene": scene, "route_a": ra, "va": va, "route_b": f["route_b"], "vb": f["vb"],
                    "angle": f["angle"], "pair_ids": f["pair_ids"], "s_v": round(s_v, 3), "t_v": t_v,
                    "t_f": tf[j], "t_first": t_first, "frames": f"frames/{name}", "steps": steps,
                })
            print(f"{scene.split('/')[1]} route {ra} v{va}: {len(fs)} forks, t_f={tf}, t_v={t_v} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        sim.close()

    with open(out / f"forks{SH.suffix(a.shard)}.jsonl", "w") as fo:
        for r in records:
            fo.write(json.dumps(r) + "\n")
    gap = [r["t_v"] - r["t_f"] for r in records]
    summary = {"forks": len(records), "skipped": dict(skipped),
               "pairs": int(sum(len(r["pair_ids"]) for r in records)),
               "t_v_minus_t_f": {"median": float(np.median(gap)), "p10": float(np.percentile(gap, 10)),
                                 "p90": float(np.percentile(gap, 90))}}
    json.dump(summary, open(out / f"summary{SH.suffix(a.shard)}.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
