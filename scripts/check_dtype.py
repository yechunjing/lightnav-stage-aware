"""精度检查：在给定精度（SA_DTYPE）下重算基座在 t_f 处的打分与贪婪解码，与已有 bf16 诊断逐项对比，
并用前向钩子记录每一层输出的最大绝对值，判断 fp16 是否溢出（fp16 最大可表示 65504）。

  SA_DTYPE=fp16 ./run_lightnav.sh scripts/check_dtype.py --n 100
输出 outputs/checks/dtype_<dtype>.json 与终端摘要。

bf16 参照：outputs/diag/val_unseen.jsonl（基座，完整指令，t_f）。两者都在同一渲染历史上计算，
差异只来自数值精度。bf16 自身的数值噪声量级见 README（HF 与 vLLM 两个 bf16 实现逐 token 一致 95–100%）。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa import lightnav_model as M                    # noqa: E402
from sa.paths import OUT, PAIRS                        # noqa: E402
from sa.rvq import RVQ                                 # noqa: E402
from sa.train_data import answer, neighbours           # noqa: E402

FP16_MAX = 65504.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    base = {json.loads(l)["pair_id"]: json.loads(l) for l in open(OUT / "diag/val_unseen.jsonl")}
    forks = {}
    for line in open(OUT / "forks/val_unseen/forks.jsonl"):
        r = json.loads(line)
        for pid in r["pair_ids"]:
            forks[pid] = r
    pairs = {json.loads(l)["pair_id"]: json.loads(l) for l in open(PAIRS / "val_unseen.jsonl")}
    ids = sorted(random.Random(a.seed).sample(sorted(base), a.n), key=lambda p: (forks[p]["frames"], p))

    engine, bundle = M.load_engine("hf")
    model, tok = bundle.model, bundle.tokenizer
    allowed = M.allowed_ids(engine)
    apos_id = torch.tensor([tok.convert_tokens_to_ids(f"<apos_{k}>") for k in range(1300)], device=bundle.device)
    rvq = RVQ()

    # ---- 逐层最大激活与非有限值
    stats = defaultdict(lambda: {"max": 0.0, "nonfinite": 0})

    def hook(name):
        def fn(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if torch.is_tensor(h) and h.is_floating_point():
                s = stats[name]
                fin = torch.isfinite(h)
                s["nonfinite"] += int((~fin).sum())
                if fin.any():
                    s["max"] = max(s["max"], float(h[fin].abs().max()))
        return fn

    hooks = []
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if cls.endswith("DecoderLayer") or cls.endswith("VisionBlock") or cls.endswith("MLP") or cls.endswith("PatchMerger"):
            hooks.append(mod.register_forward_hook(hook(name)))

    rows, cur, video_all = [], None, None
    t0 = time.time()
    for n, pid in enumerate(ids):
        f, p, b = forks[pid], pairs[pid], base[pid]
        if f["frames"] != cur:
            video_all = M.frames_to_tensor(list(np.load(OUT / "forks/val_unseen" / f["frames"])["rgb"]), bundle)
            cur = f["frames"]
        st = f["steps"][f["t_f"]]
        video = video_all[: f["t_f"] + 1]
        row = {"pair_id": pid}
        for side, instr, opos in (("A", p["instr_a"], st["opos_a"]), ("B", p["instr_b"], st["opos_b"])):
            ps = M.encode_prompt(engine, video, instr)
            lp0 = torch.log_softmax(ps.last_logits, -1)
            res = {"logits_finite": bool(torch.isfinite(ps.last_logits).all())}
            for br in ("a", "b"):
                ans = answer(st, br, opos)
                res[f"lp_g{br}"] = M.continue_logprobs(engine, ps, M.action_token_ids(tok, ans))[0]
                res[f"apos_soft_{br}"] = float(torch.logsumexp(lp0[apos_id[neighbours(ans["apos"])]], 0))
            g = M.parse_action(tok.decode(M.greedy_cached(engine, ps, allowed)))
            res["greedy"] = g
            if g is not None:
                traj = rvq.decode([g["act_l0"], g["act_l1"], g["act_l2"]])
                for br in ("a", "b"):
                    W = np.array(f[f"w_{br}_tf"])
                    res[f"d_w{br}"] = float(np.linalg.norm(traj[:, :2] - W[:, :2], axis=1).mean())
            row[side] = {"new": res, "ref": b["full"][side]}
            del ps
        rows.append(row)
        if n % 20 == 0:
            print(f"[{n + 1}/{len(ids)}] {time.time() - t0:.0f}s", flush=True)
    sec_per_pair = (time.time() - t0) / len(ids)

    # ---- 对比
    slots = ["apos", "opos", "act_l0", "act_l1", "act_l2"]
    same_seq, same_slot, same_branch, lp_diff, pref_same = [], defaultdict(list), [], [], []
    finite = []
    for r in rows:
        for side, br, ob in (("A", "a", "b"), ("B", "b", "a")):
            new, ref = r[side]["new"], r[side]["ref"]
            finite.append(new["logits_finite"])
            gn, gr = new["greedy"] or {}, ref["greedy"] or {}
            same_seq.append(all(gn.get(k) == gr.get(k) for k in slots))
            for k in slots:
                same_slot[k].append(gn.get(k) == gr.get(k))
            if "d_wa" in new and "d_wa" in ref:
                same_branch.append((new["d_wa"] < new["d_wb"]) == (ref["d_wa"] < ref["d_wb"]))
            for x in ("a", "b"):
                lp_diff += list(np.abs(np.array(new[f"lp_g{x}"]) - np.array(ref[f"lp_g{x}"])))
            cn = np.mean([new[f"apos_soft_{br}"], new[f"lp_g{br}"][2]]) > np.mean([new[f"apos_soft_{ob}"], new[f"lp_g{ob}"][2]])
            cr = np.mean([ref[f"apos_soft_{br}"], ref[f"lp_g{br}"][2]]) > np.mean([ref[f"apos_soft_{ob}"], ref[f"lp_g{ob}"][2]])
            pref_same.append(cn == cr)
    worst = sorted(stats.items(), key=lambda kv: -kv[1]["max"])[:8]
    summary = {
        "dtype": M.DTYPE_NAME, "pairs": len(rows), "sec_per_pair": round(sec_per_pair, 2),
        "all_logits_finite": bool(all(finite)),
        "layers_with_nonfinite": [k for k, v in stats.items() if v["nonfinite"] > 0],
        "max_activation": round(max(v["max"] for v in stats.values()), 1),
        "max_activation_over_fp16_limit": max(v["max"] for v in stats.values()) / FP16_MAX,
        "top_layers": [(k, round(v["max"], 1)) for k, v in worst],
        "greedy_same_5tok_%": round(100 * np.mean(same_seq), 1),
        "greedy_same_per_slot_%": {k: round(100 * np.mean(v), 1) for k, v in same_slot.items()},
        "greedy_same_branch_%": round(100 * np.mean(same_branch), 1),
        "coarse_preference_same_%": round(100 * np.mean(pref_same), 1),
        "abs_logprob_diff": {"median": round(float(np.median(lp_diff)), 4), "p90": round(float(np.percentile(lp_diff, 90)), 4),
                             "max": round(float(np.max(lp_diff)), 4)},
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    out = OUT / "checks" / f"dtype_{M.DTYPE_NAME}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summary, "rows": rows}, open(out, "w"), indent=1, default=float)
    print(json.dumps(summary, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
