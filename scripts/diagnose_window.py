"""分岔窗口诊断：在中性历史上，离分岔节点 v 不同距离处测量指令—行为绑定（lightnav 环境）。

  ./run_lightnav.sh scripts/diagnose_window.py --sample 800 [--lora outputs/train/<tag>/lora_*.pt] --tag base
  python scripts/window_summary.py outputs/diag/window_base.jsonl

对每个配对，在到 v 剩余弧长最接近 DISTS（米）的决策步上，分别用完整指令 (I_A, I_B) 与仅后缀 (S_A, S_B)：
  - 贪婪解码（评测白名单）→ 解码轨迹离该步的 W^A、W^B 哪条更近（分支判断）；
  - G_A、G_B 的逐 token log p 与 apos ±1 格邻域概率（粗粒度偏好）。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa import lightnav_model as M                     # noqa: E402
from sa.paths import OUT, PAIRS                         # noqa: E402
from sa.rvq import RVQ                                  # noqa: E402
from sa.train_data import answer, neighbours            # noqa: E402

DISTS = (1.2, 0.75, 0.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val_unseen")
    ap.add_argument("--sample", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lora", default="")
    ap.add_argument("--constrained", action="store_true", help="按位置约束解码（每个位置只允许对应类别的 token）")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--skip-suffix", action="store_true", help="不评测“只给后缀”的输入（速度约快一倍）")
    ap.add_argument("--shard", default="", help="i/n：只跑第 i 个连续分片（多卡并行）")
    a = ap.parse_args()

    root = OUT / "forks" / f"{a.split}_neutral"
    forks = {}
    for line in open(root / "forks.jsonl"):
        r = json.loads(line)
        for pid in r["pair_ids"]:
            forks[pid] = r
    pairs = [json.loads(l) for l in open(PAIRS / f"{a.split}.jsonl")]
    pairs = [p for p in pairs if p["pair_id"] in forks]
    keep = set(random.Random(a.seed).sample([p["pair_id"] for p in pairs], min(a.sample, len(pairs))))
    pairs = sorted([p for p in pairs if p["pair_id"] in keep], key=lambda p: (forks[p["pair_id"]]["frames"], p["pair_id"]))

    from sa import shard as SH
    pairs = SH.take(pairs, a.shard)
    out_path = OUT / "diag" / f"window_{a.tag}{SH.suffix(a.shard)}.jsonl"
    done = {json.loads(l)["pair_id"] for l in open(out_path)} if out_path.exists() else set()
    todo = [p for p in pairs if p["pair_id"] not in done]
    print(f"{len(pairs)} sampled pairs, {len(done)} done, {len(todo)} to go", flush=True)

    engine, bundle = M.load_engine("hf")
    if a.lora:
        from sa import lora as L
        L.load_lora(bundle.model, Path(a.lora))
        bundle.model.eval()
        print(f"loaded LoRA {a.lora}", flush=True)
    tok = bundle.tokenizer
    allowed = M.decode_allowlist(engine, a.constrained)
    apos_id = torch.tensor([tok.convert_tokens_to_ids(f"<apos_{k}>") for k in range(1300)], device=bundle.device)
    rvq = RVQ()

    def at_step(video, instr, st, opos):
        ps = M.encode_prompt(engine, video, instr)
        lp0 = torch.log_softmax(ps.last_logits, -1)
        res = {}
        for br in ("a", "b"):
            ans = answer(st, br, opos)
            res[f"lp_g{br}"] = [round(x, 4) for x in M.continue_logprobs(engine, ps, M.action_token_ids(tok, ans))[0]]
            res[f"apos_soft_{br}"] = round(float(torch.logsumexp(lp0[apos_id[neighbours(ans["apos"])]], 0)), 4)
        act = M.parse_action(tok.decode(M.greedy_cached(engine, ps, allowed)))
        res["greedy"] = act
        if act is not None:
            traj = rvq.decode([act["act_l0"], act["act_l1"], act["act_l2"]])
            for br in ("a", "b"):
                W = np.array(st[f"w_{br}"])
                res[f"d_w{br}"] = round(float(np.linalg.norm(traj[:, :2] - W[:, :2], axis=1).mean()), 4)
        del ps
        return res

    cur, video_all, t0 = None, None, time.time()
    with open(out_path, "a") as fo:
        for n, p in enumerate(todo):
            f = forks[p["pair_id"]]
            if f["frames"] != cur:
                video_all = M.frames_to_tensor(list(np.load(root / f["frames"])["rgb"]), bundle)
                cur = f["frames"]
            # 只在有参考轨迹的步（t ≥ t_f − 3）中选：val 的中性历史只存这些步；train 的存了第 0 步起的全部标签，
            # 不加限制会选到更早的步（口径与 val 不同，且缺 w_a / w_b）
            cand = [s for s in f["steps"] if "w_a" in s]
            chosen = sorted({min(cand, key=lambda s: abs(s["dist_v"] - d))["t"] for d in DISTS})
            rows = []
            for t in chosen:
                st = next(s for s in f["steps"] if s["t"] == t)
                video = video_all[: t + 1]
                rows.append({
                    "t": t, "dist_v": st["dist_v"], "div": st["div"], "after_tf": t >= f["t_f"],
                    "full": {"A": at_step(video, p["instr_a"], st, st["opos_a"]),
                             "B": at_step(video, p["instr_b"], st, st["opos_b"])},
                })
                if not a.skip_suffix:                  # 只给后缀的输入（诊断用；训练版本比较只用 full）
                    rows[-1]["suffix"] = {"A": at_step(video, p["suffix_a"], st, st["opos_a"]),
                                          "B": at_step(video, p["suffix_b"], st, st["opos_b"])}
            fo.write(json.dumps({"pair_id": p["pair_id"], "fork_id": f["fork_id"], "t_f": f["t_f"], "t_v": f["t_v"],
                                 "angle": f["angle"], "suffix_a": p["suffix_a"], "suffix_b": p["suffix_b"],
                                 "suffix_b_whole": p["suffix_b_whole"], "steps": rows}) + "\n")
            fo.flush()
            if n % 20 == 0:
                el = time.time() - t0
                print(f"[{n + 1}/{len(todo)}] {el:.0f}s eta {el / (n + 1) * (len(todo) - n - 1) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
