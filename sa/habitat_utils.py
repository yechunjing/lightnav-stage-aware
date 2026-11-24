"""habitat_sim 渲染与测地线工具（只在 habitat conda 环境中导入）。

相机参数与 LightNav-0 的 R2R-CE 评测一致：480×270，HFOV 120°，相机高 0.88 m。
世界水平面为 Habitat 的 (x, z)；航向角 phi 满足前向单位向量 f = (cos phi, sin phi)。
"""

from __future__ import annotations

import math
from pathlib import Path

import habitat_sim
import numpy as np

from sa.expert import CAM_H, H_IMG, HFOV, W_IMG
from sa.paths import SCENES


def scene_path(scene_id: str) -> str:
    s = scene_id.split("scene_datasets/")[-1]
    return str(SCENES / s)


def make_sim(scene_id: str, depth: bool = True, gpu: int = 0) -> habitat_sim.Simulator:
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = scene_path(scene_id)
    sim_cfg.enable_physics = False
    sim_cfg.gpu_device_id = gpu
    specs = []
    for uuid, typ in [("rgb", habitat_sim.SensorType.COLOR)] + ([("depth", habitat_sim.SensorType.DEPTH)] if depth else []):
        s = habitat_sim.CameraSensorSpec()
        s.uuid, s.sensor_type = uuid, typ
        s.resolution, s.hfov, s.position = [H_IMG, W_IMG], HFOV, [0.0, CAM_H, 0.0]
        specs.append(s)
    ag = habitat_sim.agent.AgentConfiguration()
    ag.sensor_specifications = specs
    sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [ag]))
    nm = Path(sim_cfg.scene_id).with_suffix(".navmesh")
    if nm.exists():
        sim.pathfinder.load_nav_mesh(str(nm))
    assert sim.pathfinder.is_loaded, f"no navmesh for {scene_id}"
    return sim


def phi_from_quat_xyzw(q) -> float:
    x, y, z, w = q
    fx, fz = -(2 * (x * z + w * y)), -(1 - 2 * (x * x + y * y))
    return math.atan2(fz, fx)


def quat_from_phi(phi: float) -> np.quaternion:
    yaw = math.atan2(-math.cos(phi), -math.sin(phi))     # Habitat 局部前向为 -Z
    return np.quaternion(math.cos(yaw / 2), 0.0, math.sin(yaw / 2), 0.0)


def render(sim, pos_xyz, rot) -> dict:
    """rot 为 np.quaternion 或 [x, y, z, w] 列表。返回 {'rgb': (H,W,3) uint8, 'depth': (H,W) float32}。"""
    st = habitat_sim.AgentState()
    st.position = np.asarray(pos_xyz, dtype=np.float32)
    if not isinstance(rot, np.quaternion):
        x, y, z, w = rot
        rot = np.quaternion(w, x, y, z)
    st.rotation = rot
    sim.get_agent(0).set_state(st, reset_sensors=True)
    obs = sim.get_sensor_observations()
    out = {"rgb": np.ascontiguousarray(obs["rgb"][..., :3])}
    if "depth" in obs:
        out["depth"] = obs["depth"]
    return out


def geodesic(sim, a, b) -> np.ndarray:
    """a→b 的导航网格最短路径点 (n, 3)；不可达时退化为直线。"""
    p = habitat_sim.ShortestPath()
    p.requested_start = sim.pathfinder.snap_point(np.asarray(a, dtype=np.float32))
    p.requested_end = sim.pathfinder.snap_point(np.asarray(b, dtype=np.float32))
    if sim.pathfinder.find_path(p) and len(p.points) >= 2 and math.isfinite(p.geodesic_distance):
        return np.array(p.points, dtype=float)
    return np.array([a, b], dtype=float)


def route_polyline(sim, nodes) -> tuple[np.ndarray, list[int]]:
    """依次连接各节点的测地线路径。返回 (点 (n,3), 每个节点在点序列中的下标)。"""
    pts = [np.asarray(nodes[0], dtype=float)]
    idx = [0]
    for a, b in zip(nodes[:-1], nodes[1:]):
        seg = geodesic(sim, a, b)
        pts.extend(seg[1:])
        idx.append(len(pts) - 1)
    return np.array(pts), idx


def floor_y(sim, x: float, z: float, y_hint: float) -> float:
    q = sim.pathfinder.snap_point(np.array([x, y_hint, z], dtype=np.float32))
    return float(q[1]) if math.isfinite(q[1]) else y_hint
