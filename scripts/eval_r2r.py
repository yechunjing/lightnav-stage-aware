"""完整 episode 的 R2R-CE 评测（通用导航能力），在 habitat 环境中运行；模型端复用 policy_server.py。

  ./run_lightnav.sh scripts/policy_server.py --port 6500 --constrained [--lora ...] &
  $HABITAT_PY scripts/eval_r2r.py --policy server --port 6500 --tag base --sample 500 [--shard 0/3]
  $HABITAT_PY scripts/eval_r2r.py --policy expert --tag expert --sample 50          # 框架自检，SR 应接近 100%
  python scripts/r2r_summary.py base v3_v100                                        # 汇总与成对比较

指标与 habitat-lab / VLN-CE 一致（LightNav-0 的评测配置 habitat_server/configs/vlnce_r2r.yaml）：
  - 动力学：VelocityAction（allow_sliding=True），线速度、角速度均低于下限即停止；至多 500 步，到达上限视为停止；
  - DistanceToGoal：智能体位置到目标的测地线距离；Success = 停止时 DistanceToGoal < 3.0 m；
  - SPL = Success × 起点到目标的测地线距离 / max(该距离, 实际行走的累计欧氏路程)；
  - OracleSuccess：途中任一步 DistanceToGoal < 3.0 m；
  - nDTW = exp(-DTW(轨迹, 参考稠密路径) / (参考点数 × 3.0))，参考路径取 {split}_gt.json.gz 的 locations。
"""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import math
import random
import sys
import time
from pathlib import Path

import habitat_sim
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from closed_loop import VelocityAgent, velocity_cmd   # noqa: E402
from sa import expert as E                            # noqa: E402
from sa import habitat_utils as HU                    # noqa: E402
from sa import shard as SH                            # noqa: E402
from sa import wire                                   # noqa: E402
from sa.paths import OUT, R2R_CE                      # noqa: E402

SUCCESS = 3.0
MAX_STEPS = 500


def geodesic_distance(sim, a, b) -> float:
    p = habitat_sim.ShortestPath()
    p.requested_start = np.asarray(a, dtype=np.float32)
    p.requested_end = np.asarray(b, dtype=np.float32)
    return float(p.geodesic_distance) if sim.pathfinder.find_path(p) else float("inf")


def dtw(a: np.ndarray, b: np.ndarray) -> float:
    """精确 DTW（欧氏距离），O(len(a)·len(b))；轨迹至多 500 点，足够快。"""
    n, m = len(a), len(b)
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        row, prev = acc[i], acc[i - 1]
        for j in range(1, m + 1):
            row[j] = d[i - 1, j - 1] + min(prev[j], row[j - 1], prev[j - 1])
    return float(acc[n, m])


def load_episodes(split: str) -> list[dict]:
    eps = json.load(gzip.open(R2R_CE / split / f"{split}.json.gz"))["episodes"]
    gt = json.load(gzip.open(R2R_CE / split / f"{split}_gt.json.gz"))
    out = []
    for e in eps:
        ins = ast.literal_eval(e["instruction"]) if isinstance(e["instruction"], str) else e["instruction"]
        text = ins["instruction_text"] if isinstance(ins, dict) else str(ins)
        ref = ast.literal_eval(e["reference_path"]) if isinstance(e["reference_path"], str) else e["reference_path"]
        out.append({"episode_id": str(e["episode_id"]), "scene": e["scene_id"], "instruction": text.strip(),
                    "start_position": e["start_position"], "start_rotation": e["start_rotation"],
                    "goal": e["goals"][0]["position"], "reference_path": ref,
                    "gt_locations": gt[str(e["episode_id"])]["locations"]})
    return out


def set_start(agent: VelocityAgent, pos, rot_xyzw) -> None:
    st = habitat_sim.AgentState()
    st.position = np.asarray(pos, dtype=np.float32)
    x, y, z, w = rot_xyzw
    st.rotation = np.quaternion(w, x, y, z)
    agent.sim.get_agent(0).set_state(st, reset_sensors=True)


def run_episode(sim, agent, conn, ep, expert_poly=None) -> dict:
    set_start(agent, ep["start_position"], ep["start_rotation"])
    goal = ep["goal"]
    start_d = geodesic_distance(sim, ep["start_position"], goal)
    if conn is not None:
        wire.send(conn, {"cmd": "start", "frames": None, "t0": 0, "instruction": ep["instruction"]})
        wire.recv(conn)
    traj, dists, stopped_by_model, s_exp = [], [], False, 0.0
    for k in range(MAX_STEPS):
        p, phi = agent.pose()
        traj.append(p.tolist())
        dists.append(geodesic_distance(sim, p, goal))
        if conn is not None:
            wire.send(conn, {"cmd": "step"}, {"rgb": agent.observe()})
            h, _ = wire.recv(conn)
            lin, ang = h["cmd"]["linear_velocity"], h["cmd"]["angular_velocity"]
        else:
            q = np.array([p[0], p[2]])
            s_exp = expert_poly.project(q, s_exp, back=1.0, ahead=3.0)
            st = E.Pose(q, phi, s_exp)
            W = E.local_traj(st, E.rollout(expert_poly, st, 10))
            idx = next((i for i, w in enumerate(W) if abs(w[0]) > 1e-6 or abs(w[2]) > 1e-6), 0)
            lin, ang = velocity_cmd(W[idx])
        if agent.step(lin, ang):
            stopped_by_model = True
            break
    p, _ = agent.pose()
    traj.append(p.tolist())
    final_d = geodesic_distance(sim, p, goal)
    dists.append(final_d)
    tr = np.array(traj)
    path_len = float(np.linalg.norm(np.diff(tr, axis=0), axis=1).sum())
    success = final_d < SUCCESS
    gt = np.array(ep["gt_locations"], dtype=float)
    ndtw = math.exp(-dtw(tr, gt) / (len(gt) * SUCCESS))
    return {"episode_id": ep["episode_id"], "scene": ep["scene"], "steps": len(traj) - 1,
            "stopped_by_model": stopped_by_model, "success": bool(success),
            "oracle_success": bool(min(dists) < SUCCESS),
            "spl": float(success) * start_d / max(start_d, path_len) if math.isfinite(start_d) else 0.0,
            "ne": final_d, "path_length": path_len, "start_geodesic": start_d, "ndtw": ndtw,
            "traj": np.round(tr[::2], 2).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val_unseen")
    ap.add_argument("--policy", choices=["server", "expert"], default="server")
    ap.add_argument("--port", type=int, default=6500)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sample", type=int, default=0, help="随机抽取 N 个 episode（0 = 全部）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default="")
    ap.add_argument("--episodes-from", default="", help="只在该结果文件中出现过的 episode 里抽样（与已有模型同一批对比）")
    a = ap.parse_args()

    eps = load_episodes(a.split)
    if a.episodes_from:
        keep = {json.loads(l)["episode_id"] for l in open(a.episodes_from)}
        eps = [e for e in eps if e["episode_id"] in keep]
    if a.sample:
        keep = set(random.Random(a.seed).sample([e["episode_id"] for e in eps], a.sample))
        eps = [e for e in eps if e["episode_id"] in keep]
    eps.sort(key=lambda e: (e["scene"], int(e["episode_id"])))
    eps = SH.take(eps, a.shard)
    out = OUT / "r2r" / f"{a.split}_{a.tag}{SH.suffix(a.shard)}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["episode_id"] for l in open(out)} if out.exists() else set()
    print(f"{len(eps)} episodes, {len(done)} done", flush=True)

    conn = None
    if a.policy == "server":
        for _ in range(600):
            try:
                conn = wire.connect(a.port)
                break
            except ConnectionRefusedError:
                time.sleep(2)
        assert conn is not None, "policy server not reachable"

    cur, sim, agent, t0 = None, None, None, time.time()
    with open(out, "a") as fo:
        for n, ep in enumerate(eps):
            if ep["episode_id"] in done:
                continue
            if ep["scene"] != cur:
                if sim is not None:
                    sim.close()
                sim = HU.make_sim(ep["scene"], depth=False)
                agent = VelocityAgent(sim)
                cur = ep["scene"]
            poly = None
            if a.policy == "expert":
                pts, _ = HU.route_polyline(sim, ep["reference_path"])
                poly = E.Polyline(pts[:, [0, 2]], pts[:, 1])
            r = run_episode(sim, agent, conn, ep, poly)
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            if n % 10 == 0:
                print(f"[{n + 1}/{len(eps)}] ep {ep['episode_id']} success={r['success']} ne={r['ne']:.2f} "
                      f"steps={r['steps']}  {time.time() - t0:.0f}s", flush=True)
    if conn is not None:
        wire.send(conn, {"cmd": "close"})
    rows = [json.loads(l) for l in open(out)]
    print(f"\n{len(rows)} episodes: SR {100 * np.mean([r['success'] for r in rows]):.1f}  "
          f"SPL {100 * np.mean([r['spl'] for r in rows]):.1f}  NE {np.mean([r['ne'] for r in rows]):.2f}  "
          f"OS {100 * np.mean([r['oracle_success'] for r in rows]):.1f}  nDTW {100 * np.mean([r['ndtw'] for r in rows]):.1f}")


if __name__ == "__main__":
    main()
