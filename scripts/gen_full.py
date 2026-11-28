"""第 4 版数据：沿 train 路线 A 的完整参考路线（起点 → 终点 → 停止）渲染历史，并给出每一步的标签（habitat 环境）。

  $HABITAT_PY scripts/gen_full.py --split train [--shard i/n] [--limit N]

用途：训练时在完整路线上随机取决策步（尤其接近终点与停止的步），做向基座的蒸馏，
保留基座的停止与路线跟随行为（第 3 版只见过分岔窗口，完整 episode 中不会适时停止）。

专家与 gen_forks.py 相同（标定过的纯追踪 + 导航网格滑动），走到终点后追加 N_STOP 个停止步：
可行点 = 停止（1299），轨迹码 = RVQ 停止码。目标点标签按 episode 终点投影与深度遮挡给出。

输出 outputs/forks/<split>_full/：
  frames/<route>.npz   rgb (T,270,480,3) uint8，pose (T,4)
  full.jsonl           每条路线一行：route、scene、episode_ids、instructions、goal、t_goal（到达终点的步）、
                       steps[t] = {codes, apos, opos, remain}（remain：沿路线到终点的剩余弧长，米）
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
from sa import shard as SH                  # noqa: E402
from sa.paths import OUT                    # noqa: E402
from sa.routes import load_routes           # noqa: E402
from sa.rvq import RVQ                      # noqa: E402

N_STOP = 2
MAX_STEPS = 600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--shard", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    out = OUT / "forks" / f"{a.split}_full"
    (out / "frames").mkdir(parents=True, exist_ok=True)
    fork_routes = {json.loads(l)["route_a"] for l in open(OUT / "forks" / a.split / "forks.jsonl")}
    routes = load_routes(a.split)
    todo = sorted((r for tid, r in routes.items() if tid in fork_routes), key=lambda r: (r.scene, r.traj_id))
    todo = SH.take(todo, a.shard)
    if a.limit:
        todo = todo[: a.limit]
    jl = out / f"full{SH.suffix(a.shard)}.jsonl"
    done = {json.loads(l)["route"] for l in open(jl)} if jl.exists() else set()
    rvq = RVQ()
    stop_codes = list(rvq.stop_codes)
    print(f"{len(todo)} routes, {len(done)} done", flush=True)

    by_scene = collections.defaultdict(list)
    for r in todo:
        if r.traj_id not in done:
            by_scene[r.scene].append(r)
    t0, n = time.time(), 0
    with open(jl, "a") as fo:
        for scene, rs in by_scene.items():
            sim = HU.make_sim(scene, depth=True)
            for r in rs:
                ep0 = r.episodes[0]
                pts, idx = HU.route_polyline(sim, r.path)
                A = G.Route(pts, idx)
                cons = G.make_constrain(sim, A)
                pose = E.Pose(np.array([ep0["start_position"][0], ep0["start_position"][2]]),
                              HU.phi_from_quat_xyzw(ep0["start_rotation"]), 0.0)
                poses = [pose]
                while A.poly.length - pose.s >= E.STEP * 0.5 and len(poses) < MAX_STEPS:
                    pose = E.step(A.poly, pose, cons)
                    poses.append(pose)
                t_goal = len(poses) - 1
                poses += [poses[-1]] * N_STOP
                goal = ep0["goal"]
                rgb, pose_arr, steps = [], [], []
                for t, p in enumerate(poses):
                    y = HU.floor_y(sim, p.p[0], p.p[1], A.poly.height_at(p.s))
                    obs = HU.render(sim, [p.p[0], y, p.p[1]], HU.quat_from_phi(p.phi))
                    rgb.append(obs["rgb"])
                    pose_arr.append([p.p[0], y, p.p[1], p.phi])
                    remain = max(A.poly.length - p.s, 0.0)
                    if t > t_goal:                                   # 停止步
                        codes, apos = stop_codes, E.APOS_STOP
                    else:
                        codes = list(rvq.encode(G.refs(A, p, cons))[0])
                        apos = E.apos_label(A.poly, p, y, obs["depth"])
                    steps.append({"codes": codes, "apos": int(apos),
                                  "opos": int(E.opos_label(p.p, p.phi, y, goal, obs["depth"])),
                                  "remain": round(remain, 3)})
                np.savez_compressed(out / "frames" / f"{r.traj_id}.npz", rgb=np.stack(rgb), pose=np.array(pose_arr))
                fo.write(json.dumps({"route": r.traj_id, "scene": scene, "frames": f"frames/{r.traj_id}.npz",
                                     "episode_ids": [e["episode_id"] for e in r.episodes],
                                     "instructions": [e["instruction"] for e in r.episodes],
                                     "goal": goal, "t_goal": t_goal, "steps": steps}) + "\n")
                fo.flush()
                n += 1
                if n % 20 == 0:
                    print(f"[{n}] route {r.traj_id}: {len(poses)} steps (t_goal {t_goal})  {time.time() - t0:.0f}s", flush=True)
            sim.close()
    print(f"done: {n} routes in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
