"""挖掘合成反事实分岔：在 train 路线 A 的子指令边界节点 v 上，从 R2R train + EnvDrop 路线合并出的导航图中
找出在 v 处走向别处的分支 B（扩展版数据的第 1 步；后缀 S_B 由 VLM 生成，见 gen_suffix.py）。

  $LIGHTNAV_ENV/bin/python scripts/mine_branches.py [--split train] [--seed 0]

规则：
  - 决策点 v = A 的第 vi 个节点（1-based），要求 A 的某条指令在 v 处满足 FGR2R 前缀条件（fgr2r.prefix_ok），
    且覆盖分支边的子指令 k **恰好从 v 开始**（chunk_view[k][0] == vi），使前缀 P 恰好描述到 v、生成的后缀从 v 开始描述；
  - 分支 B 的第一步 u：经过 v 的某条 train / EnvDrop 路线在 v 之后的下一个节点，u 不是 A 的前后节点，与 A 的下一步夹角 ≥ 45°，
    且该延续不回到 A 在 v 之前走过的节点；
  - 每个 (A, v, u) 只保留一条延续：截取 v 之后至多 MAX_NODES 个节点，v 之后的长度在 [MIN_LEN, MAX_LEN] 内，随机选一条；
  - 已有真实分岔（outputs/pairs/<split>.jsonl 中同一 A、v、且 B 的下一节点相同）的分支跳过（那些已有人写的后缀）。

输出 outputs/pairs/<split>_syn_raw.jsonl：字段与 build_pairs.py 相同（route_b 为合成 id，vb = va，path_b = A 到 v + 延续），
suffix_b / instr_b 留空，待 gen_suffix.py 填入。另写 <split>_syn_raw_summary.json。
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa import fgr2r as F                       # noqa: E402
from sa.paths import PAIRS, R2R_CE              # noqa: E402
from sa.routes import load_routes, path_length  # noqa: E402

ANGLE_MIN = 45.0
MAX_NODES = 4
MIN_LEN, MAX_LEN = 2.0, 12.0


def rk(q):
    return tuple(round(x, 2) for x in q)


def angle(v, a, b):
    u = np.array(a)[[0, 2]] - np.array(v)[[0, 2]]
    w = np.array(b)[[0, 2]] - np.array(v)[[0, 2]]
    c = u @ w / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-9)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    routes = load_routes(a.split)
    fg = F.load_fgr2r(a.split)
    joint = json.load(gzip.open(R2R_CE / "joint_train_envdrop" / "joint_train_envdrop.gz"))["episodes"]
    orig = {}                                             # (scene, 取整坐标) → 原始坐标
    cont = collections.defaultdict(list)                  # (scene, v) → 经过 v 的路线在 v 之后的延续（含 v）
    seen = set()
    for e in joint:
        p = [list(map(float, q)) for q in e["reference_path"]]
        key = (e["scene_id"], tuple(rk(q) for q in p))
        if key in seen:
            continue
        seen.add(key)
        for q in p:
            orig.setdefault((e["scene_id"], rk(q)), q)
        for j in range(len(p) - 1):
            cont[(e["scene_id"], rk(p[j]))].append([rk(q) for q in p[j:j + 1 + MAX_NODES]])

    real = set()                                          # 已有真实分岔：(A, va, B 的下一节点)
    for l in open(PAIRS / f"{a.split}.jsonl"):
        r = json.loads(l)
        real.add((r["route_a"], r["va"], rk(r["path_b"][r["vb"]])))

    # FGR2R 指令 → episode（与 build_pairs.py 相同的文本匹配）
    def norm_text(s):
        return " ".join(s.lower().split())

    stat = collections.Counter()
    out = open(PAIRS / f"{a.split}_syn_raw.jsonl", "w")
    nb = 0
    for tid, r in sorted(routes.items()):
        if tid not in fg:
            continue
        subs = F.parse(fg[tid])
        by_text = {norm_text(e["instruction"]): e for e in r.episodes}
        nodes = [rk(q) for q in r.path]
        for vi in range(2, len(nodes)):
            v, nxt, prv = nodes[vi - 1], nodes[vi], nodes[vi - 2]
            # 满足前缀条件、且覆盖分支边的子指令恰好从 v 开始的指令
            instr = []
            for i, (s, view) in enumerate(subs):
                k = F.prefix_ok(s, view, vi)
                if k is not None and view[k][0] == vi:
                    instr.append((i, k))
            if not instr:
                continue
            stat["decision_points"] += 1
            firsts = collections.defaultdict(list)
            for c in cont[(r.scene, v)]:
                u = c[1]
                if u in (nxt, prv) or angle(v, nxt, u) < ANGLE_MIN or any(q in nodes[: vi - 1] for q in c[1:]):
                    continue
                if (tid, vi, u) in real:
                    stat["skip_real_fork"] += 1
                    continue
                L = sum(math.hypot(c[t + 1][0] - c[t][0], c[t + 1][2] - c[t][2]) for t in range(len(c) - 1))
                if MIN_LEN <= L <= MAX_LEN:
                    firsts[u].append((tuple(c), L))
            if not firsts:
                continue
            stat["decision_points_with_branch"] += 1
            for u, cs in sorted(firsts.items()):
                c, L = rng.choice(sorted(set(cs)))
                path_b = [list(map(float, q)) for q in r.path[: vi - 1]] + [orig[(r.scene, q)] for q in c]
                nb += 1
                stat["branches"] += 1
                for i, k in instr:
                    ep = by_text.get(norm_text(fg[tid]["instructions"][i]))
                    sp = F.split_text(fg[tid]["instructions"][i], subs[i][0], k)
                    if ep is None or sp is None:
                        stat["drop_align"] += 1
                        continue
                    stat["pairs"] += 1
                    rec = {
                        "pair_id": f"{a.split}syn-{tid}-b{nb}-v{vi}-{i}",
                        "split": f"{a.split}_syn", "scene": r.scene,
                        "route_a": tid, "route_b": f"syn{nb}", "va": vi, "vb": vi,
                        "angle": round(angle(v, nxt, u), 2), "shared_edges": 0,
                        "len_start_to_v": round(path_length(r.path, vi), 3), "len_b_after_v": round(L, 3),
                        "episode_a": ep["episode_id"], "episode_b": None,
                        "instr_a": fg[tid]["instructions"][i].strip(),
                        "prefix": sp.prefix, "suffix_a": sp.suffix, "suffix_b": None, "instr_b": None,
                        "suffix_b_whole": False,
                        "path_a": r.path, "path_b": path_b,
                        "goal_a": ep["goal"], "goal_b": path_b[-1],
                        "start_position": ep["start_position"], "start_rotation": ep["start_rotation"],
                    }
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    out.close()
    summary = dict(stat)
    (PAIRS / f"{a.split}_syn_raw_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
