"""沿参考路线行驶的“专家”与相关几何（仅依赖 numpy）。

专家用于：① 生成导航历史 H 的逐步位姿；② 在任一位姿处生成两条分支的 10 步参考局部轨迹 W^A、W^B。
运动学参数按 LightNav-0 在 R2R-CE 上的实际输出标定（episode 664，94 步 × 10 个航点）：
    前进 0.15 m / 步（中位数 0.150，p90 0.151）；行进中转角 ≤ 20° / 步；侧向位移≈0；
    原地转向较少（约 10%），仅在航向偏差较大时出现。
航点 k 对应 k 个决策步之后的位姿（与实际执行轨迹相比，第 10 个航点平均偏差 0.17 m）。

世界坐标取 Habitat 的 (x, z) 水平面，航向用前向单位向量 f=(fx, fz) 表示。
自我坐标系：x 向前，y 向左 = (fz, -fx)，theta 逆时针为正（左转为正）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

STEP = 0.15                 # m / 步
MAX_TURN = math.radians(20)       # 行进中每步最大转角
INPLACE_TURN = math.radians(30)   # 原地转向每步转角（环境上限 30°/步）
INPLACE_THRESH = math.radians(60)  # 航向偏差超过该值时原地转向
LOOKAHEAD = 0.6             # 纯追踪前视距离（m）
APOS_LOOKAHEAD = 2.8        # 可行点标签：沿路线前方 2.8 m 的点（按模型输出标定）
HORIZON = 10


def heading_vec(phi: float) -> np.ndarray:
    return np.array([math.cos(phi), math.sin(phi)])


def ego(p0: np.ndarray, phi0: float, p: np.ndarray, phi: float | None = None) -> tuple:
    """世界点 p（及航向 phi）在位姿 (p0, phi0) 的自我坐标系下的 (x 前, y 左[, theta 逆时针])。"""
    f = heading_vec(phi0)
    left = np.array([f[1], -f[0]])
    d = np.asarray(p, dtype=float) - p0
    x, y = float(d @ f), float(d @ left)
    if phi is None:
        return x, y
    return x, y, (-(phi - phi0) + math.pi) % (2 * math.pi) - math.pi


class Polyline:
    def __init__(self, pts: np.ndarray, ys: np.ndarray | None = None):
        pts = np.asarray(pts, dtype=float)
        keep = [0] + [i for i in range(1, len(pts)) if np.linalg.norm(pts[i] - pts[i - 1]) > 1e-4]
        self.p = pts[keep]
        self.y = None if ys is None else np.asarray(ys, dtype=float)[keep]
        seg = np.linalg.norm(np.diff(self.p, axis=0), axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.cum[-1])

    def at(self, s: float) -> np.ndarray:
        s = min(max(s, 0.0), self.length)
        i = min(int(np.searchsorted(self.cum, s, side="right")) - 1, len(self.p) - 2)
        r = (s - self.cum[i]) / max(self.cum[i + 1] - self.cum[i], 1e-9)
        return self.p[i] + r * (self.p[i + 1] - self.p[i])

    def height_at(self, s: float) -> float:
        if self.y is None:
            return 0.0
        s = min(max(s, 0.0), self.length)
        i = min(int(np.searchsorted(self.cum, s, side="right")) - 1, len(self.p) - 2)
        r = (s - self.cum[i]) / max(self.cum[i + 1] - self.cum[i], 1e-9)
        return float(self.y[i] + r * (self.y[i + 1] - self.y[i]))

    def project(self, q: np.ndarray, s_prev: float, back: float = 0.3, ahead: float = 1.0) -> float:
        """q 在 [s_prev-back, s_prev+ahead] 窗口内最近点的弧长（保证进度单调、不跳到别的路段）。"""
        lo, hi = max(s_prev - back, 0.0), min(s_prev + ahead, self.length)
        i0 = max(int(np.searchsorted(self.cum, lo, side="right")) - 1, 0)
        i1 = min(int(np.searchsorted(self.cum, hi, side="right")), len(self.p) - 1)
        best, best_s = 1e18, s_prev
        for i in range(i0, max(i1, i0 + 1)):
            a, b = self.p[i], self.p[i + 1]
            ab = b - a
            t = float(np.clip((q - a) @ ab / max(ab @ ab, 1e-12), 0, 1))
            d = float(np.linalg.norm(a + t * ab - q))
            s = self.cum[i] + t * float(np.linalg.norm(ab))
            if d < best and lo - 1e-6 <= s <= hi + 1e-6:
                best, best_s = d, s
        return max(best_s, s_prev - back)


@dataclass
class Pose:
    p: np.ndarray        # (x, z)
    phi: float           # 世界航向角（f = (cos, sin)）
    s: float             # 沿当前所跟随路线的弧长进度


def step(poly: Polyline, pose: Pose, constrain=None) -> Pose:
    """专家前进一个决策步。到达终点后原地不动（对应停止动作）。

    constrain(p_old, p_new, s) -> p：可选的可通行约束（如导航网格滑动），与 Habitat 速度控制的行为一致。
    """
    if poly.length - pose.s < STEP * 0.5:
        return Pose(pose.p.copy(), pose.phi, pose.s)
    target = poly.at(pose.s + LOOKAHEAD)
    x, y = ego(pose.p, pose.phi, target)
    err = math.atan2(y, x)                         # >0：目标在左侧
    if abs(err) > INPLACE_THRESH:
        dth = math.copysign(min(abs(err), INPLACE_TURN), err)
        return Pose(pose.p.copy(), pose.phi - dth, pose.s)
    dth = float(np.clip(err, -MAX_TURN, MAX_TURN))
    d = min(STEP, poly.length - pose.s)
    phi_mid = pose.phi - dth / 2                   # 左转（dth>0）对应世界航向角减小
    p = pose.p + d * heading_vec(phi_mid)
    if constrain is not None:
        p = constrain(pose.p, p, pose.s)
    s = poly.project(p, pose.s)
    return Pose(p, pose.phi - dth, s)


def rollout(poly: Polyline, pose: Pose, n: int, constrain=None) -> list[Pose]:
    out = []
    for _ in range(n):
        pose = step(poly, pose, constrain)
        out.append(pose)
    return out


def local_traj(start: Pose, future: list[Pose]) -> np.ndarray:
    """未来 n 个位姿 → 自我坐标系 (n, 3)，与模型航点同一约定。"""
    return np.array([ego(start.p, start.phi, q.p, q.phi) for q in future])


# ---------------------------------------------------------------- 指点标签
W_IMG, H_IMG, HFOV, CAM_H = 480, 270, 120.0, 0.88
FOCAL = (W_IMG / 2) / math.tan(math.radians(HFOV / 2))
APOS_ROTL, APOS_ROTR, APOS_STOP = 1297, 1298, 1299


def project_point(x: float, y: float, dz_up: float) -> tuple[float, float] | None:
    """自我坐标 (x 前, y 左) 且高度比相机低 dz_up 的点 → 像素 (u, v)；在相机后方返回 None。"""
    if x <= 0.05:
        return None
    return W_IMG / 2 + FOCAL * (-y) / x, H_IMG / 2 + FOCAL * dz_up / x


def point_id(u: float, v: float) -> int:
    col = int(min(max(u / W_IMG, 0.0), 0.999999) * 48)
    row = int(min(max(v / H_IMG, 0.0), 0.999999) * 27)
    return 1 + row * 48 + col


def apos_label(poly: Polyline, pose: Pose, agent_floor_y: float, depth: np.ndarray | None = None,
               tol: float = 0.3) -> int:
    """可行点：参考路线前方 APOS_LOOKAHEAD 处的投影格；到终点给停止，不在视野内给原地转向。

    给出深度图时考虑遮挡：从 2.8 m 处向近处以 0.1 m 步长回退，取第一个在画面内且未被遮挡的路线点
    （拐角后的路线点会落在墙上）。在 episode 664 上，与模型实际 apos 输出相差不超过 1 格的比例
    由 60.6%（不考虑遮挡）提高到 76.6%。
    """
    remain = poly.length - pose.s
    if remain < STEP * 0.5:
        return APOS_STOP
    look = min(APOS_LOOKAHEAD, remain)
    first = None
    for L in (np.arange(look, 0.29, -0.1) if depth is not None else [look]):
        s = pose.s + L
        x, y = ego(pose.p, pose.phi, poly.at(s))
        uv = project_point(x, y, agent_floor_y + CAM_H - poly.height_at(s))
        if uv is None or not (0 <= uv[0] < W_IMG and 0 <= uv[1] < H_IMG):
            if first is None:
                first = APOS_ROTL if math.atan2(y, x) > 0 else APOS_ROTR
            continue
        if depth is None or depth[int(uv[1]), int(uv[0])] >= x - tol:
            return point_id(*uv)
    if first is not None:
        return first
    return apos_label(poly, pose, agent_floor_y)


def opos_label(p0: np.ndarray, phi0: float, agent_floor_y: float, goal_xyz, depth: np.ndarray | None,
               tol: float = 0.5) -> int:
    """目标点标签：episode 终点投影到画面内且未被遮挡时给出所在格，否则为 0（不可见）。

    遮挡判断：深度图（相机坐标系 z 深度）在投影像素处的值不小于目标前向距离 - tol。
    """
    x, y = ego(p0, phi0, np.array([goal_xyz[0], goal_xyz[2]]))
    uv = project_point(x, y, agent_floor_y + CAM_H - goal_xyz[1])
    if uv is None or not (0 <= uv[0] < W_IMG and 0 <= uv[1] < H_IMG):
        return 0
    if depth is not None:
        d = float(depth[int(uv[1]), int(uv[0])])
        if d > 0 and d < x - tol:
            return 0
    return point_id(*uv)
