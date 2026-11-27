"""阶段 2：分岔处的开环诊断（报告 2.2.3 节）。在 lightnav 环境中运行，结果逐行追加，可中断续跑。

  ./run_lightnav.sh scripts/diagnose.py --split val_unseen [--limit N] [--kl-steps 4] [--delta 5]
  python scripts/diag_summary.py outputs/diag/val_unseen.jsonl        # 汇总指标

对每个指令级配对，在 t_f 处：
  - 完整指令 I_A、I_B 与仅后缀 S_A、S_B 四种输入下，贪婪解码（评测白名单）得到 5 个动作 token；
  - 两条参考动作 G_A、G_B（apos + opos(各指令自己的标签) + 3 个轨迹 token）的逐 token log p；
  - apos 的 ±1 格邻域概率（用于对标签偏差不敏感的变体）；
  - 贪婪解码轨迹与 W^A、W^B 的平均距离（判断解码结果进入哪条分支）。
在共同阶段内均匀取 kl-steps 个决策步，以共同参考动作 teacher forcing，记录两条完整指令下
apos/l0/l1/l2 四个位置的对称 KL。共同阶段 T_s = {t < min(t_f - Δ, t_same)}，t_same 为两条分支的参考动作
（apos 与轨迹 token）首次出现不同的决策步：apos 标签看前方 2.8 m，比轨迹（1.5 m）更早进入不同分支，
若只用 t_f - Δ，约 12% 的“共同阶段”步里两条指令的正确 apos 本就不同，其 KL 不应计为过早响应。
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa import lightnav_model as M      # noqa: E402
from sa.paths import OUT, PAIRS          # noqa: E402
from sa.rvq import RVQ                   # noqa: E402

KL_POS = [0, 2, 3, 4]     # apos, l0, l1, l2（opos 两条指令各自不同，不计入）
# apos 的块池化：27×48 格按 3×4 合并为 9×12 = 108 块，另加 3 个哨兵（左转 / 右转 / 停止）与 apos_0
BLOCK = np.zeros(1300, dtype=np.int64)
for _k in range(1, 1297):
    _r, _c = divmod(_k - 1, 48)
    BLOCK[_k] = 1 + (_r // 3) * 12 + _c // 4
BLOCK[0], BLOCK[1297], BLOCK[1298], BLOCK[1299] = 0, 109, 110, 111


def neighbours(pid: int) -> list[int]:
    if not 1 <= pid <= 1296:
        return [pid]
    r, c = divmod(pid - 1, 48)
    return [1 + rr * 48 + cc for rr in range(max(r - 1, 0), min(r + 2, 27)) for cc in range(max(c - 1, 0), min(c + 2, 48))]


def answer(step: dict, branch: str, opos: int) -> dict:
    c = step[f"codes_{branch}"]
    return {"apos": step[f"apos_{branch}"], "opos": opos, "act_l0": c[0], "act_l1": c[1], "act_l2": c[2]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val_unseen")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0, help="均匀随机抽取 N 个配对（训练后快速对比用）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kl-steps", type=int, default=4)
    ap.add_argument("--delta", type=int, default=5)
    ap.add_argument("--out", default="")
    ap.add_argument("--shard", default="", help="i/n：只跑第 i 个连续分片（多卡并行）")
    ap.add_argument("--lora", default="", help="训练得到的 LoRA 权重（outputs/train/<tag>/lora_*.pt）")
    ap.add_argument("--constrained", action="store_true", help="按位置约束解码（每个位置只允许对应类别的 token）")
    a = ap.parse_args()

    root = OUT / "forks" / a.split
    forks = {}
    for line in open(root / "forks.jsonl"):
        r = json.loads(line)
        for pid in r["pair_ids"]:
            forks[pid] = r
    pairs = [json.loads(l) for l in open(PAIRS / f"{a.split}.jsonl")]
    pairs = [p for p in pairs if p["pair_id"] in forks]
    pairs.sort(key=lambda p: (forks[p["pair_id"]]["frames"], p["pair_id"]))
    if a.sample:
        import random
        keep = set(random.Random(a.seed).sample([p["pair_id"] for p in pairs], a.sample))
        pairs = [p for p in pairs if p["pair_id"] in keep]
    if a.limit:
        pairs = pairs[: a.limit]
    from sa import shard as SH
    pairs = SH.take(pairs, a.shard)

    out_path = Path(a.out) if a.out else OUT / "diag" / f"{a.split}.jsonl"
    out_path = out_path.with_name(out_path.stem + SH.suffix(a.shard) + out_path.suffix)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(l)["pair_id"] for l in open(out_path)}
    todo = [p for p in pairs if p["pair_id"] not in done]
    print(f"{len(pairs)} pairs with fork labels, {len(done)} done, {len(todo)} to go", flush=True)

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
    block = torch.tensor(BLOCK, device=bundle.device)

    def pooled_apos(lp_row):
        p = torch.softmax(lp_row[apos_id], 0)
        return torch.zeros(112, device=p.device, dtype=p.dtype).index_add_(0, block, p).clamp_min(1e-12)

    def ids_of(ans):
        return M.action_token_ids(tok, ans)

    def at_fork(video, instr: str, step: dict, opos: int, WA, WB) -> dict:
        st = M.encode_prompt(engine, video, instr)
        lp0 = torch.log_softmax(st.last_logits, -1)
        res = {"prompt_len": st.p0}
        for br in ("a", "b"):
            ans = answer(step, br, opos)
            res[f"lp_g{br}"] = [round(x, 4) for x in M.continue_logprobs(engine, st, ids_of(ans))[0]]
            res[f"apos_soft_{br}"] = round(float(torch.logsumexp(lp0[apos_id[neighbours(ans['apos'])]], 0)), 4)
        g = M.greedy_cached(engine, st, allowed)
        act = M.parse_action(tok.decode(g))
        res["greedy"] = act
        if act is not None:
            traj = rvq.decode([act["act_l0"], act["act_l1"], act["act_l2"]])
            res["traj"] = np.round(traj, 3).tolist()
            res["d_wa"] = round(float(np.linalg.norm(traj[:, :2] - WA[:, :2], axis=1).mean()), 4)
            res["d_wb"] = round(float(np.linalg.norm(traj[:, :2] - WB[:, :2], axis=1).mean()), 4)
        return res

    cur_frames, video_all = None, None
    t0 = time.time()
    with open(out_path, "a") as fo:
        for n, p in enumerate(todo):
            f = forks[p["pair_id"]]
            if f["frames"] != cur_frames:
                rgb = np.load(root / f["frames"])["rgb"]
                video_all = M.frames_to_tensor(list(rgb), bundle)
                cur_frames = f["frames"]
            tf = f["t_f"]
            step = f["steps"][tf]
            WA, WB = np.array(f["w_a_tf"]), np.array(f["w_b_tf"])
            video = video_all[: tf + 1]
            row = {"pair_id": p["pair_id"], "fork_id": f["fork_id"], "t_f": tf, "angle": f["angle"],
                   "suffix_b_whole": p["suffix_b_whole"], "label": {k: step[k] for k in step if k != "s"}}
            row["full"] = {"A": at_fork(video, p["instr_a"], step, step["opos_a"], WA, WB),
                           "B": at_fork(video, p["instr_b"], step, step["opos_b"], WA, WB)}
            row["suffix"] = {"A": at_fork(video, p["suffix_a"], step, step["opos_a"], WA, WB),
                             "B": at_fork(video, p["suffix_b"], step, step["opos_b"], WA, WB)}

            # 共同阶段对称 KL
            t_same = next((t for t, s in enumerate(f["steps"])
                           if s["apos_a"] != s["apos_b"] or s["codes_a"] != s["codes_b"]), tf)
            hi = min(tf - a.delta, t_same)
            row["t_same"] = t_same
            kl = []
            if hi > 0 and a.kl_steps > 0:
                ts = sorted(set(np.linspace(0, hi - 1, min(a.kl_steps, hi)).round().astype(int).tolist()))
                for t in ts:
                    s = f["steps"][t]
                    rows = []
                    for instr, opos in ((p["instr_a"], s["opos_a"]), (p["instr_b"], s["opos_b"])):
                        st = M.encode_prompt(engine, video_all[: t + 1], instr)
                        _, full = M.continue_logprobs(engine, st, ids_of(answer(s, "a", opos)), keep_full=True)
                        rows.append(full[KL_POS])
                        del st
                    la, lb = rows
                    pa, pb = la.exp(), lb.exp()
                    sym = 0.5 * ((pa * (la - lb)).sum(-1) + (pb * (lb - la)).sum(-1))
                    qa, qb = pooled_apos(la[0]), pooled_apos(lb[0])
                    blk = 0.5 * ((qa * (qa.log() - qb.log())).sum() + (qb * (qb.log() - qa.log())).sum())
                    kl.append({"t": t, "div": s["div"], "sym_kl": [round(float(x), 5) for x in sym],
                               "apos_block_kl": round(float(blk), 5)})
            row["kl"] = kl
            fo.write(json.dumps(row) + "\n")
            fo.flush()
            if n % 20 == 0:
                el = time.time() - t0
                print(f"[{n + 1}/{len(todo)}] {p['pair_id']}  {el:.0f}s  eta {el / (n + 1) * (len(todo) - n - 1) / 60:.0f} min",
                      flush=True)


if __name__ == "__main__":
    main()
