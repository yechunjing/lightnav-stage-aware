"""R2R-CE 参考路线读取与路线分岔匹配（构建流程第 ① 步与第 ③ 步的夹角筛选）。

分岔定义：同一场景中两条不同参考路线经过同一条有向边 u→v，且在 v 之后去往不同节点。
节点身份用坐标（保留两位小数）判断，与 aa_assets_chunjing/data/fork_stats.py 一致。
"""

from __future__ import annotations

import ast
import collections
import gzip
import json
import math
from dataclasses import dataclass, field

from .paths import R2R_CE


def _lit(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


@dataclass
class Route:
    traj_id: int
    scene: str
    nodes: list            # [(x, y, z)]，两位小数，用于判等
    path: list             # 原始坐标
    episodes: list = field(default_factory=list)   # [{"episode_id", "instruction", "goal", "start_position", "start_rotation"}]


def load_routes(split: str) -> dict[int, Route]:
    eps = json.load(gzip.open(R2R_CE / split / f"{split}.json.gz"))["episodes"]
    routes: dict[int, Route] = {}
    for e in eps:
        tid = int(e["trajectory_id"])
        path = _lit(e["reference_path"])
        if tid not in routes:
            routes[tid] = Route(tid, e["scene_id"], [tuple(round(x, 2) for x in p) for p in path], path)
        ins = _lit(e["instruction"])
        routes[tid].episodes.append({
            "episode_id": str(e["episode_id"]),
            "instruction": ins["instruction_text"],
            "goal": _lit(e["goals"])[0]["position"],
            "start_position": _lit(e["start_position"]),
            "start_rotation": _lit(e["start_rotation"]),
        })
    return routes


@dataclass
class Fork:
    scene: str
    a: int            # 路线 A 的 trajectory_id
    b: int
    va: int           # v 在路线 A 中的 1-based 节点序号（与 FGR2R chunk_view 一致）
    vb: int
    angle: float      # 两条分支方向的水平夹角（度）
    shared_edges: int  # 自 v 向前两条路线连续重合的有向边数


def find_forks(routes: dict[int, Route]) -> list[Fork]:
    by_scene = collections.defaultdict(dict)
    for tid, r in routes.items():
        by_scene[r.scene][tid] = r.nodes
    forks = []
    for scene, pm in by_scene.items():
        edge = collections.defaultdict(list)
        for tid, n in pm.items():
            for i in range(len(n) - 2):                 # v 不能是路线终点
                edge[(n[i], n[i + 1])].append((tid, i + 1))
        for (u, v), occ in edge.items():
            for x in range(len(occ)):
                for y in range(x + 1, len(occ)):
                    (ta, ia), (tb, ib) = occ[x], occ[y]
                    na, nb = pm[ta], pm[tb]
                    if ta == tb or na[ia + 1] == nb[ib + 1]:
                        continue
                    da = (na[ia + 1][0] - v[0], na[ia + 1][2] - v[2])
                    db = (nb[ib + 1][0] - v[0], nb[ib + 1][2] - v[2])
                    ang = abs(math.degrees(math.atan2(da[0] * db[1] - da[1] * db[0], da[0] * db[0] + da[1] * db[1])))
                    k = 0
                    while ia - k - 1 >= 0 and ib - k - 1 >= 0 and na[ia - k - 1] == nb[ib - k - 1]:
                        k += 1
                    forks.append(Fork(scene, ta, tb, ia + 1, ib + 1, ang, k))
    return forks


def path_length(path, upto: int) -> float:
    """沿路线从起点到第 upto 个节点（1-based）的水平路程。"""
    return sum(math.hypot(path[i + 1][0] - path[i][0], path[i + 1][2] - path[i][2]) for i in range(upto - 1))
