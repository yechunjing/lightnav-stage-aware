"""闭环分岔测试（报告 2.2.3 节 CFS / PDR），在 habitat 环境中运行。

  ./run_lightnav.sh scripts/policy_server.py --port 6111 &          # 模型端
  /home/ubuntu/miniforge3/envs/habitat/bin/python scripts/closed_loop.py --split val_unseen --policy server
  /home/ubuntu/miniforge3/envs/habitat/bin/python scripts/closed_loop.py --policy expert   # 测试框架自检

每个可构造配对的路线对取一个有向分岔与一组指令对。智能体置于路线 A 第 t_f − Δ 步的位姿，
此前的观测沿用渲染历史，此后由策略自主决策，至多 60 个决策步；I_A、I_B 各执行一次。
动力学与 habitat-lab VelocityAction 相同（VelocityControl.integrate_transform + 导航网格 try_step 滑动，
线速度、角速度均低于下限时视为停止）。

进入分支的判定：智能体离 v 至少 c_X = min(1.5 m, 0.8 × 该分支长度)，且到该分支（v 之后 5 m 内的参考路径）
的距离小于到另一条分支与共同路段的距离、并在 1.0 m 以内（且智能体已到达 v 或已离开共同路段 0.5 m 以上）；执行结束（停止或步数用尽）时仍未判定的，
若已离开 v 0.5 m 以上且明显更靠近某条分支（距离差 > 0.2 m、距离 < 1.0 m），按最近分支计。报告原定义“到达该分支下一节点 1.0 m 范围内”
在下一节点离 v 很近时会失效（如 v 与下一节点相距 0.9 m，智能体一到 v 就被判为进入该分支），
这里同时记录该口径（entered_node）供对照。
CFS = 两次执行均进入对应分支的配对比例；PDR = 到达 v（1.0 m 内）之前偏离共同路段超过 1.0 m 的执行比例。

--to-goal（2026-11-29）：进入分支后不结束，继续执行到策略停止或 200 步，按 R2R 口径判定：结束时到该指令终点的测地线距离
< 3 m 为成功（success）；同时离另一条指令的终点 ≥ 3 m 为可区分的成功（disc_success）。配对成功 = 两条指令都成功。
动机：78% 的分岔有一支在 v 之后 < 3 m 就到终点，原 CFS 会把“停在自己终点附近”判为失败。结果写到 tag 前加 goal_ 的文件。

--record（2026-12-01，反事实 DAgger 的数据采集；隐含 --to-goal）：执行时记录每一步的观测，并在策略实际到达的位姿上
计算专家标签（朝该指令对应分支的参考折线：纯追踪 10 步轨迹 → RVQ 码、可行点、目标点；剩余路程 < 半步时为停止），
以及到参考折线的偏离 dev。画面写到 outputs/dagger/<split>_<tag>/<fork_id>_<a|b>.npz（rgb、pose），
标签写在每次执行记录的 "rec" 字段：{"file", "hist", "t0", "labels": [...]}；第 k 个标签对应视频 hist[:t0] + rgb[:k+1]。
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import habitat_sim
import magnum as mn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa import expert as E                 # noqa: E402
from sa import habitat_utils as HU         # noqa: E402
from sa import wire                        # noqa: E402
from sa.paths import OUT, PAIRS            # noqa: E402

DAGGER_SEARCH = (1.0, 3.0)   # 专家投影的进度窗口（向后、向前，m）

DT, LIN, ANG = 0.1, (0.0, 2.5), (-300.0, 300.0)
MIN_LIN, MIN_ANG = 0.01, 0.5
REACH = 1.0          # m，到达节点的判定半径
DEV = 1.0            # m，过早偏离阈值
COMMIT = 1.5         # m，判定进入分支时离 v 的最小距离
BRANCH_LEN = 5.0     # m，分支参考路径取 v 之后的长度
MAX_STEPS = 60
GOAL_MAX_STEPS = 200  # --to-goal：t0 处到终点的剩余路程 p99 12.7 m、最长 15.5 m（专家 0.15 m/步约 100 步）
SUCCESS = 3.0         # m，R2R 成功半径


def select_cases(split: str) -> list[tuple[dict, dict]]:
    """每个无序路线对取一个有向分岔（fork_id 字典序最小）与其第一组指令对。"""
    pairs = {json.loads(l)["pair_id"]: json.loads(l) for l in open(PAIRS / f"{split}.jsonl")}
    chosen = {}
    for line in open(OUT / "forks" / split / "forks.jsonl"):
        f = json.loads(line)
        key = tuple(sorted((f["route_a"], f["route_b"])))
        if key not in chosen or f["fork_id"] < chosen[key]["fork_id"]:
            chosen[key] = f
    return [(f, pairs[sorted(f["pair_ids"])[0]]) for f in sorted(chosen.values(), key=lambda r: r["fork_id"])]


class VelocityAgent:
    """habitat-lab VelocityAction 的等价实现（allow_sliding=True）。"""

    def __init__(self, sim):
        self.sim = sim
        vc = habitat_sim.physics.VelocityControl()
        vc.controlling_lin_vel = vc.controlling_ang_vel = True
        vc.lin_vel_is_local = vc.ang_vel_is_local = True
        self.vc = vc

    def set_pose(self, xyz, phi):
        st = habitat_sim.AgentState()
        st.position = np.asarray(xyz, dtype=np.float32)
        st.rotation = HU.quat_from_phi(phi)
        self.sim.get_agent(0).set_state(st, reset_sensors=True)

    def observe_full(self) -> dict:
        obs = self.sim.get_sensor_observations()
        return {"rgb": np.ascontiguousarray(obs["rgb"][..., :3]), "depth": obs.get("depth")}

    def observe(self) -> np.ndarray:
        return np.ascontiguousarray(self.sim.get_sensor_observations()["rgb"][..., :3])

    def pose(self):
        st = self.sim.get_agent(0).get_state()
        q = st.rotation
        phi = HU.phi_from_quat_xyzw([q.x, q.y, q.z, q.w])
        return np.array(st.position, dtype=float), phi

    def step(self, lin_raw: float, ang_raw: float) -> bool:
        """执行一个速度指令；返回 True 表示触发停止。"""
        lin = LIN[0] + (lin_raw + 1.0) / 2.0 * (LIN[1] - LIN[0])
        ang = ANG[0] + (ang_raw + 1.0) / 2.0 * (ANG[1] - ANG[0])
        if abs(lin) < MIN_LIN and abs(ang) < MIN_ANG:
            return True
        self.vc.linear_velocity = np.array([0.0, 0.0, -lin])
        self.vc.angular_velocity = np.array([0.0, math.radians(ang), 0.0])
        ag = self.sim.get_agent(0)
        st = ag.get_state()
        q = st.rotation
        rs = habitat_sim.RigidState(mn.Quaternion(mn.Vector3(q.x, q.y, q.z), q.w), mn.Vector3(st.position))
        goal = self.vc.integrate_transform(DT, rs)
        pos = self.sim.pathfinder.try_step(st.position, goal.translation)
        new = habitat_sim.AgentState()
        new.position = np.asarray(pos, dtype=np.float32)
        r = goal.rotation
        new.rotation = np.quaternion(r.scalar, *r.vector)
        ag.set_state(new, reset_sensors=False)
        return False


def velocity_cmd(w) -> tuple[float, float]:
    """lightnav.velocity.first_waypoint_to_velocity_cmd 的等价实现（专家自检用）。"""
    def raw(v, lo, hi):
        return float(np.clip(2.0 * (v - lo) / (hi - lo) - 1.0, -1.0, 1.0))
    return raw(w[0] / DT, *LIN), raw(math.degrees(w[2]) / DT, *ANG)


def geodesic_distance(sim, a, b) -> float:
    p = habitat_sim.ShortestPath()
    p.requested_start = np.asarray(a, dtype=np.float32)
    p.requested_end = np.asarray(b, dtype=np.float32)
    return float(p.geodesic_distance) if sim.pathfinder.find_path(p) else float("inf")


def hdist(p, q) -> float:
    return math.hypot(p[0] - q[0], p[2] - q[2]) if abs(p[1] - q[1]) < 1.5 else float("inf")


def seg_dist(p, pts) -> float:
    q = np.array([p[0], p[2]])
    best = float("inf")
    for a, b in zip(pts[:-1, [0, 2]], pts[1:, [0, 2]]):
        ab = b - a
        t = float(np.clip((q - a) @ ab / max(ab @ ab, 1e-12), 0, 1))
        best = min(best, float(np.linalg.norm(a + t * ab - q)))
    return best


def expert_label(sim, poly, p, phi, s_prev, depth, goal, rvq):
    """策略实际位姿上的专家标签（朝 poly 的终点）。返回 (标签 dict, 新进度 s)。"""
    q = np.array([p[0], p[2]])
    if s_prev is None:
        s = float(np.argmin([np.linalg.norm(poly.at(t) - q) for t in np.arange(0, poly.length, 0.05)]) * 0.05)
    else:
        s = poly.project(q, s_prev, back=DAGGER_SEARCH[0], ahead=DAGGER_SEARCH[1])
    pose = E.Pose(q, phi, s)
    remain = poly.length - s
    pf = sim.pathfinder

    def cons(p_old, p_new, s_):
        y_ = poly.height_at(s_)
        r = pf.try_step(np.array([p_old[0], y_, p_old[1]], dtype=np.float32), np.array([p_new[0], y_, p_new[1]], dtype=np.float32))
        r = np.asarray(r, dtype=float)
        return r[[0, 2]] if np.all(np.isfinite(r)) else p_new
    if remain < E.STEP * 0.5:
        codes, apos = list(rvq.stop_codes), E.APOS_STOP
    else:
        codes = [int(c) for c in rvq.encode(E.local_traj(pose, E.rollout(poly, pose, E.HORIZON, cons)))[0]]
        apos = E.apos_label(poly, pose, float(p[1]), depth)
    lab = {"codes": codes, "apos": int(apos), "opos": int(E.opos_label(q, phi, float(p[1]), goal, depth)),
           "dev": round(float(np.linalg.norm(poly.at(s) - q)), 3), "remain": round(float(remain), 3), "s": round(float(s), 3)}
    return lab, s


def truncate(pts, length):
    seg = np.linalg.norm(np.diff(pts[:, [0, 2]], axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    k = int(np.searchsorted(cum, length)) + 1
    return pts[: max(k, 2)]


def run_episode(sim, agent, conn, f, pair, which, shared, nodes, t0, frames_path, polys, branches,
                to_goal=False, goals=None, max_steps=MAX_STEPS, record=None):
    """record：None 或 {"dir": Path, "rvq": RVQ}（--record 模式）。"""
    commit = {k: min(COMMIT, 0.8 * float(np.linalg.norm(np.diff(b[:, [0, 2]], axis=0), axis=1).sum()))
              for k, b in branches.items()}
    pose_arr = np.load(frames_path)["pose"]
    x, y, z, phi = pose_arr[t0]
    agent.set_pose([x, y, z], phi)
    instr = pair["instr_a"] if which == "a" else pair["instr_b"]
    if conn is not None:
        wire.send(conn, {"cmd": "start", "frames": str(frames_path), "t0": int(t0), "instruction": instr})
        wire.recv(conn)
    v, next_a, next_b = nodes
    traj, texts = [], []
    reached_v, max_dev_pre_v, entered, entered_node, stopped = None, 0.0, None, None, False
    entered_step, min_own = None, float("inf")
    s_exp = None
    rec_rgb, rec_lab, s_lab = [], [], None
    for k in range(max_steps):
        p, phi = agent.pose()
        traj.append([*p.tolist(), phi])
        d_sh = seg_dist(p, shared)
        if reached_v is None:
            max_dev_pre_v = max(max_dev_pre_v, d_sh)
            if hdist(p, v) < REACH:
                reached_v = k
        if entered_node is None:
            da, db = hdist(p, next_a), hdist(p, next_b)
            if min(da, db) < REACH:
                entered_node = "a" if da <= db else "b"
        da, db = seg_dist(p, branches["a"]), seg_dist(p, branches["b"])
        best = "a" if da <= db else "b"
        rv = hdist(p, v)
        left_shared = reached_v is not None or d_sh > 0.5      # 尚在 v 之前的共同路段上时不判定
        if entered is None and left_shared and (rv >= commit[best] and min(da, db) < min(REACH, d_sh)
                                                or rv == float("inf") and min(da, db) < REACH):
            entered, entered_step = best, k
            if not to_goal:
                break
        if to_goal:
            min_own = min(min_own, geodesic_distance(sim, p, goals[which]))
        rgb_now = None
        if record is not None:
            ob = agent.observe_full()
            lab, s_lab = expert_label(sim, polys[which], p, phi, s_lab, ob["depth"], goals[which], record["rvq"])
            rec_rgb.append(ob["rgb"])
            rec_lab.append(lab)
            rgb_now = ob["rgb"]
        if conn is not None:
            wire.send(conn, {"cmd": "step"}, {"rgb": rgb_now if rgb_now is not None else agent.observe()})
            h, _ = wire.recv(conn)
            texts.append(h["text"])
            lin, ang = h["cmd"]["linear_velocity"], h["cmd"]["angular_velocity"]
        else:                                    # 专家策略：沿指令对应分支的参考折线
            poly = polys[which]
            q = np.array([p[0], p[2]])
            s_exp = poly.project(q, s_exp if s_exp is not None else 0.0, back=1.0, ahead=3.0) \
                if s_exp is not None else float(np.argmin([np.linalg.norm(poly.at(s) - q) for s in
                                                            np.arange(0, poly.length, 0.1)]) * 0.1)
            st = E.Pose(q, phi, s_exp)
            W = E.local_traj(st, E.rollout(poly, st, 10))
            idx = next((i for i, w in enumerate(W) if abs(w[0]) > 1e-6 or abs(w[2]) > 1e-6), 0)
            lin, ang = velocity_cmd(W[idx])
        if agent.step(lin, ang):
            stopped = True
            break
    p, phi = agent.pose()
    traj.append([*p.tolist(), phi])
    if entered is None:
        da, db = seg_dist(p, branches["a"]), seg_dist(p, branches["b"])
        if hdist(p, v) >= 0.5 and min(da, db) < REACH and abs(da - db) > 0.2:
            entered = "a" if da < db else "b"
    goal_rec = {}
    if to_goal:
        other = "b" if which == "a" else "a"
        d_own, d_oth = geodesic_distance(sim, p, goals[which]), geodesic_distance(sim, p, goals[other])
        goal_rec = {"d_goal_own": round(d_own, 3), "d_goal_other": round(d_oth, 3), "success": d_own < SUCCESS,
                    "disc_success": d_own < SUCCESS and d_oth >= SUCCESS, "oracle": min(min_own, d_own) < SUCCESS,
                    "entered_step": entered_step, "hit_cap": not stopped and len(traj) - 1 >= max_steps}
    if record is not None and rec_rgb:
        name = f"{f['fork_id']}_{which}.npz"
        np.savez_compressed(record["dir"] / name, rgb=np.stack(rec_rgb), pose=np.array(traj[: len(rec_rgb)], dtype=np.float32))
        goal_rec["rec"] = {"file": str(record["dir"] / name), "hist": str(frames_path), "t0": int(t0), "labels": rec_lab}
    return {"which": which, "entered": entered, "correct": entered == which, "entered_node": entered_node,
            **goal_rec, "reached_v": reached_v,
            "max_dev_pre_v": round(max_dev_pre_v, 3), "premature": max_dev_pre_v > DEV,
            "steps": len(traj) - 1, "stopped": stopped, "traj": np.round(traj, 3).tolist(), "texts": texts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val_unseen")
    ap.add_argument("--policy", choices=["server", "expert"], default="server")
    ap.add_argument("--port", type=int, default=6111)
    ap.add_argument("--delta", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--shard", default="", help="i/n：只跑第 i 个连续分片（多卡并行，每片配一个 policy_server）")
    ap.add_argument("--to-goal", action="store_true", help="执行到策略停止，按到终点的测地线距离判定（见文件头）")
    ap.add_argument("--max-steps", type=int, default=0, help="默认 60；--to-goal 时 200")
    ap.add_argument("--record", action="store_true", help="采集 DAgger 数据（隐含 --to-goal，见文件头）")
    ap.add_argument("--cases", default="", help="只跑该文件中列出的 fork_id（每行一个；DAgger 抽样用）")
    a = ap.parse_args()
    if a.record:
        a.to_goal = True
    max_steps = a.max_steps or (GOAL_MAX_STEPS if a.to_goal else MAX_STEPS)

    cases = select_cases(a.split)
    if a.cases:
        keep = set(open(a.cases).read().split())
        cases = [c for c in cases if c[0]["fork_id"] in keep]
    if a.limit:
        cases = cases[: a.limit]
    from sa import shard as SH
    cases = SH.take(cases, a.shard)
    out = OUT / "closed_loop" / f"{a.split}_{'goal_' if a.to_goal else ''}{a.tag or a.policy}{SH.suffix(a.shard)}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    record = None
    if a.record:
        from sa.rvq import RVQ
        rdir = OUT / "dagger" / f"{a.split}_{a.tag or a.policy}"
        rdir.mkdir(parents=True, exist_ok=True)
        record = {"dir": rdir, "rvq": RVQ()}
    done = {json.loads(l)["fork_id"] for l in open(out)} if out.exists() else set()
    print(f"{len(cases)} cases, {len(done)} done", flush=True)

    conn = None
    if a.policy == "server":
        for _ in range(600):
            try:
                conn = wire.connect(a.port)
                break
            except ConnectionRefusedError:
                time.sleep(2)
        assert conn is not None, "policy server not reachable"

    cur_scene, sim, agent = None, None, None
    t_start = time.time()
    with open(out, "a") as fo:
        for n, (f, pair) in enumerate(cases):
            if f["fork_id"] in done:
                continue
            if f["scene"] != cur_scene:
                if sim is not None:
                    sim.close()
                sim = HU.make_sim(f["scene"], depth=a.record)
                agent = VelocityAgent(sim)
                cur_scene = f["scene"]
            ptsA, idxA = HU.route_polyline(sim, pair["path_a"])
            shared = ptsA[: idxA[f["va"] - 1] + 1]
            v = ptsA[idxA[f["va"] - 1]]
            nodes = (v, np.array(pair["path_a"][f["va"]]), np.array(pair["path_b"][f["vb"]]))
            tail, _ = HU.route_polyline(sim, [list(v)] + pair["path_b"][f["vb"]:])
            ptsB = np.concatenate([shared, tail[1:]])
            polys = {"a": E.Polyline(ptsA[:, [0, 2]], ptsA[:, 1]), "b": E.Polyline(ptsB[:, [0, 2]], ptsB[:, 1])}
            branches = {"a": truncate(ptsA[idxA[f["va"] - 1]:], BRANCH_LEN), "b": truncate(tail, BRANCH_LEN)}
            t0 = max(f["t_f"] - a.delta, 0)
            frames_path = OUT / "forks" / a.split / f["frames"]
            goals = {"a": f["goal_a"], "b": f["goal_b"]}
            runs = [run_episode(sim, agent, conn, f, pair, w, shared, nodes, t0, frames_path, polys, branches,
                                a.to_goal, goals, max_steps, record) for w in ("a", "b")]
            rec = {"fork_id": f["fork_id"], "pair_id": pair["pair_id"], "t0": t0, "t_f": f["t_f"],
                   "angle": f["angle"], "suffix_b_whole": pair["suffix_b_whole"],
                   "cfs": all(r["correct"] for r in runs), "runs": runs}
            if a.to_goal:
                rec["pair_success"] = all(r["success"] for r in runs)
                rec["pair_disc"] = all(r["disc_success"] for r in runs)
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            if n % 10 == 0:
                print(f"[{n + 1}/{len(cases)}] {f['fork_id']} "
                      f"A→{runs[0]['entered']} B→{runs[1]['entered']} dev {runs[0]['max_dev_pre_v']:.2f}/"
                      f"{runs[1]['max_dev_pre_v']:.2f}  {time.time() - t_start:.0f}s", flush=True)
    if conn is not None:
        wire.send(conn, {"cmd": "close"})
    rows = [json.loads(l) for l in open(out)]
    runs = [r for row in rows for r in row["runs"]]
    print(f"\n{len(rows)} cases: CFS {100 * np.mean([r['cfs'] for r in rows]):.1f}%  "
          f"run-level correct {100 * np.mean([r['correct'] for r in runs]):.1f}%  "
          f"PDR {100 * np.mean([r['premature'] for r in runs]):.1f}%  "
          f"undecided {100 * np.mean([r['entered'] is None for r in runs]):.1f}%  | node-reach CFS "
          f"{100 * np.mean([all(r['entered_node'] == r['which'] for r in row['runs']) for row in rows]):.1f}%")
    if a.to_goal:
        print(f"to-goal: pair SR {100 * np.mean([r['pair_success'] for r in rows]):.1f}%  "
              f"pair disc SR {100 * np.mean([r['pair_disc'] for r in rows]):.1f}%  "
              f"run SR {100 * np.mean([r['success'] for r in runs]):.1f}%  "
              f"hit cap {100 * np.mean([r['hit_cap'] for r in runs]):.1f}%  "
              f"mean steps {np.mean([r['steps'] for r in runs]):.1f}")


if __name__ == "__main__":
    main()
