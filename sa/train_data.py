"""训练样本：从 gen_forks.py 的输出中抽取 (H, I_A, I_B, G_A, G_B, t_f, t_s)。"""

from __future__ import annotations

import collections
import json
import random
from dataclasses import dataclass

import numpy as np

from sa.paths import OUT, PAIRS


def answer(step: dict, branch: str, opos: int) -> dict:
    c = step[f"codes_{branch}"]
    return {"apos": step[f"apos_{branch}"], "opos": opos, "act_l0": c[0], "act_l1": c[1], "act_l2": c[2]}


def neighbours(pid: int) -> list[int]:
    """apos 格 pid 及其 ±1 格邻域（3×3）；哨兵（转向 / 停止）只含自身。"""
    if not 1 <= pid <= 1296:
        return [pid]
    r, c = divmod(pid - 1, 48)
    return [1 + rr * 48 + cc for rr in range(max(r - 1, 0), min(r + 2, 27)) for cc in range(max(c - 1, 0), min(c + 2, 48))]


def t_same(fork: dict) -> int:
    """两条分支参考动作（apos 与轨迹 token）首次不同的决策步。"""
    return next((t for t, s in enumerate(fork["steps"])
                 if s["apos_a"] != s["apos_b"] or s["codes_a"] != s["codes_b"]), fork["t_f"])


@dataclass
class Sample:
    fork: dict
    pair: dict
    frames: str
    t_f: int
    t_s: int | None          # 共同阶段的一个决策步（可能不存在）
    t_w: int                 # 分岔监督所在的决策步：t_f（第 1 版）或分岔窗口 [t_f, t_v] 内随机一步（第 2 版）


class ForkSet:
    """variant=""：gen_forks.py 的历史（沿 A 行驶）；variant="_neutral"：gen_neutral.py --all-steps 的中性历史。
    fork_step="tf"：分岔监督只在 t_f；"window"：在 [t_f, t_v] 内均匀取一步（需中性历史，两条指令看到的画面相同）。"""

    def __init__(self, split: str, delta: int = 5, max_tf: int = 10**9, seed: int = 0,
                 variant: str = "", fork_step: str = "tf"):
        self.root = OUT / "forks" / f"{split}{variant}"
        self.fork_step = fork_step
        pairs = {json.loads(l)["pair_id"]: json.loads(l) for l in open(PAIRS / f"{split}.jsonl")}
        self.forks = [json.loads(l) for l in open(self.root / "forks.jsonl")]
        self.forks = [f for f in self.forks if f["t_f"] <= max_tf]
        for f in self.forks:                       # 只保留配对文件中仍存在的配对（合成数据经判别过滤后）
            f["pair_ids"] = [x for x in f["pair_ids"] if x in pairs]
        self.forks = [f for f in self.forks if f["pair_ids"]]
        for f in self.forks:
            assert f.get("t_first", 0) == 0, "steps 需从第 0 步开始（gen_neutral.py --all-steps）"
        if fork_step == "window":
            assert all("t_v" in f for f in self.forks) and variant == "_neutral", "window 监督需要中性历史"
        self.pairs = pairs
        self.delta = delta
        self.rng = random.Random(seed)
        self._cache: collections.OrderedDict = collections.OrderedDict()

    def __len__(self):
        return len(self.forks)

    def sample(self) -> Sample:
        f = self.rng.choice(self.forks)
        p = self.pairs[self.rng.choice(f["pair_ids"])]
        hi = min(f["t_f"] - self.delta, t_same(f))
        ts = self.rng.randrange(hi) if hi > 0 else None
        tw = self.rng.randint(f["t_f"], min(f["t_v"], len(f["steps"]) - 1)) if self.fork_step == "window" else f["t_f"]
        return Sample(f, p, str(self.root / f["frames"]), f["t_f"], ts, tw)

    def frames(self, path: str) -> np.ndarray:
        if path not in self._cache:
            self._cache[path] = np.load(path)["rgb"]
            if len(self._cache) > 16:
                self._cache.popitem(last=False)
        self._cache.move_to_end(path)
        return self._cache[path]


class MixForkSet:
    """多个 ForkSet 按权重混合抽样（如真实分岔 train + 合成分岔 train_syn）。frames() 按路径缓存，与来源无关。"""

    def __init__(self, sets: list, weights: list[float], seed: int = 0):
        assert len(sets) == len(weights) and sets
        self.sets, self.weights = sets, [w / sum(weights) for w in weights]
        self.rng = random.Random(seed + 7)

    def __len__(self):
        return sum(len(s) for s in self.sets)

    def sample(self) -> Sample:
        return self.rng.choices(self.sets, weights=self.weights)[0].sample()

    def frames(self, path: str) -> np.ndarray:
        return self.sets[0].frames(path)


class DaggerSet:
    """反事实 DAgger 数据（closed_loop.py --record）：策略在分岔附近实际到达的状态 + 朝指令对应分支的专家标签。

    sample() → dict(video_parts=(hist, t0, rec, k), instr, ans, dev)；视频 = hist 的前 t0 帧 + rec 的前 k+1 帧。
    max_dev：偏离参考折线超过该值的状态丢弃（专家标签不可靠）。"""

    def __init__(self, files: list[str], pair_splits: list[str], max_dev: float = 2.0, seed: int = 0, min_remain: float = 0.0):
        pairs = {}
        for sp in pair_splits:
            for l in open(PAIRS / f"{sp}.jsonl"):
                r = json.loads(l)
                pairs[r["pair_id"]] = r
        self.items, n_all = [], 0
        for fn in files:
            for l in open(fn):
                row = json.loads(l)
                p = pairs[row["pair_id"]]
                for x in row["runs"]:
                    rec = x.get("rec")
                    if not rec:
                        continue
                    instr = p["instr_a"] if x["which"] == "a" else p["instr_b"]
                    for k, lab in enumerate(rec["labels"]):
                        n_all += 1
                        # min_remain：离终点（沿路线）不足该值的状态不用——专家只在剩余 < 半步时标停止，
                        # 策略在终点 0.5 m 附近的正确停止会被标成“继续走”（v4a_dag3 因此出现不停）
                        if lab["dev"] <= max_dev and lab["remain"] >= min_remain:
                            self.items.append((rec["hist"], rec["t0"], rec["file"], k, instr, lab))
        self.n_all = n_all
        self.rng = random.Random(seed + 29)
        self._cache: collections.OrderedDict = collections.OrderedDict()

    def __len__(self):
        return len(self.items)

    def sample(self) -> dict:
        hist, t0, rec, k, instr, lab = self.rng.choice(self.items)
        c = lab["codes"]
        return {"parts": (hist, t0, rec, k), "instr": instr, "dev": lab["dev"],
                "ans": {"apos": lab["apos"], "opos": lab["opos"], "act_l0": c[0], "act_l1": c[1], "act_l2": c[2]}}

    def _load(self, path):
        if path not in self._cache:
            self._cache[path] = np.load(path)["rgb"]
            if len(self._cache) > 32:
                self._cache.popitem(last=False)
        self._cache.move_to_end(path)
        return self._cache[path]

    def video(self, parts) -> list:
        hist, t0, rec, k = parts
        return list(self._load(hist)[:t0]) + list(self._load(rec)[: k + 1])


class FullRouteSet:
    """gen_full.py 的完整路线（起点 → 终点 → 停止）。sample() 返回 (路线记录, 指令, 决策步 t, 帧文件)。

    以概率 tail_prob 在最后 tail 步（接近终点与停止步）中取，否则在全路线均匀取：
    停止行为只发生在少数几步，均匀采样几乎学不到。"""

    def __init__(self, split: str, tail: int = 15, tail_prob: float = 0.5, seed: int = 0):
        self.root = OUT / "forks" / f"{split}_full"
        self.routes = []
        for f in sorted(self.root.glob("full*.jsonl")):
            self.routes += [json.loads(l) for l in open(f)]
        assert self.routes, f"no routes in {self.root}"
        self.tail, self.tail_prob = tail, tail_prob
        self.rng = random.Random(seed + 1)

    def __len__(self):
        return len(self.routes)

    def sample(self):
        r = self.rng.choice(self.routes)
        n = len(r["steps"])
        t = self.rng.randrange(max(n - self.tail, 0), n) if self.rng.random() < self.tail_prob else self.rng.randrange(n)
        return r, self.rng.choice(r["instructions"]), t, str(self.root / r["frames"])
