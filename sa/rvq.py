"""RVQ 轨迹码本的编码（参考轨迹 → 3 个 <act_l*> token）与解码。

解码与 LightNav-0 lightnav.traj_vocab.RVQBundle.decode_waypoints 完全相同：
    各级码字求和 → 除以 Jacobian 权重 → reshape (H, 3) 的逐步 SE(2) 增量 → 复合成自我坐标系下的绝对位姿。
编码是它的逆：码本训练目标为 ade_v1（位置平均误差 + 0.3 × 航向误差），这里用 beam search 在
三级码本上直接最小化同一目标。

坐标约定（与模型输出一致）：x 向前，y 向左，theta 逆时针为正（弧度）；第 k 个位姿是 k 个决策步后的位姿。
本模块只依赖 numpy，可在 habitat 与 lightnav 两个环境中使用。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sa.paths import ACTION_TOKENIZER


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def compose(deltas: np.ndarray) -> np.ndarray:
    """(..., H, 3) 逐步增量 → (..., H, 3) 绝对位姿；与 traj_vocab.compose_to_abs 一致。"""
    deltas = np.asarray(deltas, dtype=np.float64)
    *b, H, _ = deltas.shape
    out = np.empty((*b, H, 3))
    x = np.zeros(b); y = np.zeros(b); th = np.zeros(b)
    for j in range(H):
        dx, dy, dth = deltas[..., j, 0], deltas[..., j, 1], deltas[..., j, 2]
        c, s = np.cos(th), np.sin(th)
        x = x + c * dx - s * dy
        y = y + s * dx + c * dy
        th = wrap(th + dth)
        out[..., j, 0], out[..., j, 1], out[..., j, 2] = x, y, th
    return out


def decompose(poses: np.ndarray) -> np.ndarray:
    """compose 的逆：(H, 3) 绝对位姿 → (H, 3) 逐步增量（前一位姿局部坐标系下）。"""
    poses = np.asarray(poses, dtype=np.float64)
    prev = np.zeros(3)
    out = []
    for p in poses:
        c, s = np.cos(prev[2]), np.sin(prev[2])
        dx, dy = p[0] - prev[0], p[1] - prev[1]
        out.append([c * dx + s * dy, -s * dx + c * dy, wrap(p[2] - prev[2])])
        prev = p
    return np.array(out)


class RVQ:
    def __init__(self, path: Path = ACTION_TOKENIZER):
        man = json.loads((Path(path) / "manifest.json").read_text())
        assert man["representation"] == "se2_diff" and man["feature_space"] == "weighted_diff"
        self.H = int(man["horizon"])
        self.codebooks = [np.load(Path(path) / f).astype(np.float64) for f in man["codebook_files"]]
        self.w = np.load(Path(path) / man["jacobian_weights_file"]).astype(np.float64)
        self.heading_weight = float(man["encode"].get("heading_weight", 0.3))
        self.stop_codes = tuple(man["stop"]["codes"])

    def decode(self, codes) -> np.ndarray:
        feat = sum(cb[int(c)] for cb, c in zip(self.codebooks, codes))
        return compose((feat / self.w).reshape(self.H, 3))

    def _cost(self, poses: np.ndarray, target: np.ndarray) -> np.ndarray:
        pos = np.linalg.norm(poses[..., :2] - target[:, :2], axis=-1).mean(-1)
        head = np.abs(wrap(poses[..., 2] - target[:, 2])).mean(-1)
        return pos + self.heading_weight * head

    def encode(self, target: np.ndarray, beam: int = 8) -> tuple[tuple[int, int, int], float]:
        """(H, 3) 目标位姿 → (codes, cost)。逐级扩展所有码字，按解码后的 ADE 目标保留前 beam 个。"""
        target = np.asarray(target, dtype=np.float64)
        beams = [((), np.zeros(self.codebooks[0].shape[1]))]
        for lvl, cb in enumerate(self.codebooks):
            cand_codes, cand_feat = [], []
            for codes, feat in beams:
                cand_codes += [codes + (k,) for k in range(cb.shape[0])]
                cand_feat.append(feat[None] + cb)
            feats = np.concatenate(cand_feat)
            poses = compose((feats / self.w).reshape(len(feats), self.H, 3))
            cost = self._cost(poses, target)
            keep = np.argsort(cost)[: (beam if lvl < len(self.codebooks) - 1 else 1)]
            beams = [(cand_codes[i], feats[i]) for i in keep]
            best_cost = float(cost[keep[0]])
        return beams[0][0], best_cost
