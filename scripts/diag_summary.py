"""汇总 diagnose.py 的输出为诊断指标（只依赖 numpy）。

  python scripts/diag_summary.py outputs/diag/val_unseen.jsonl [--exclude-whole]

ℓ(G|I) 的三种口径：
  exact4 : 报告定义，apos + 3 个轨迹 token 的平均 log p（opos 作为前缀给定，不计入）
  coarse : apos 取 ±1 格邻域概率，轨迹只取第 0 级码字（对细粒度标签偏差不敏感）
  l0     : 只取第 0 级轨迹码字
另给出贪婪解码轨迹的分支判断（离哪条参考轨迹更近）。
"""

import argparse
import json

import numpy as np


def ell(res, br, kind):
    lp = res[f"lp_g{br}"]
    if kind == "exact4":
        return np.mean([lp[0], lp[2], lp[3], lp[4]])
    if kind == "coarse":
        return np.mean([res[f"apos_soft_{br}"], lp[2]])
    if kind == "l0":
        return lp[2]
    raise ValueError(kind)


def same_seq(ra, rb, with_opos=True):
    ga, gb = ra["greedy"], rb["greedy"]
    if ga is None or gb is None:
        return False
    keys = ["apos", "opos", "act_l0", "act_l1", "act_l2"] if with_opos else ["apos", "act_l0", "act_l1", "act_l2"]
    return all(ga[k] == gb[k] for k in keys)


def block(rows, key):
    out = {}
    out["Same seq. (5 tok)"] = 100 * np.mean([same_seq(r[key]["A"], r[key]["B"]) for r in rows])
    out["Same seq. (no opos)"] = 100 * np.mean([same_seq(r[key]["A"], r[key]["B"], False) for r in rows])
    for kind in ("exact4", "coarse", "l0"):
        dA = np.array([ell(r[key]["A"], "a", kind) - ell(r[key]["A"], "b", kind) for r in rows])
        dB = np.array([ell(r[key]["B"], "b", kind) - ell(r[key]["B"], "a", kind) for r in rows])
        out[f"d̄ [{kind}]"] = float(np.mean(0.5 * (dA + dB)))
        out[f"Both+ [{kind}] %"] = 100 * float(np.mean((dA > 0) & (dB > 0)))
        out[f"  ΔA>0 / ΔB>0 [{kind}] %"] = f"{100 * np.mean(dA > 0):.1f} / {100 * np.mean(dB > 0):.1f}"
    ga = [r[key]["A"]["greedy"] or {} for r in rows]
    gb = [r[key]["B"]["greedy"] or {} for r in rows]
    out["same apos %"] = 100 * float(np.mean([x.get("apos") == y.get("apos") for x, y in zip(ga, gb)]))
    out["same l0 %"] = 100 * float(np.mean([x.get("act_l0") == y.get("act_l0") for x, y in zip(ga, gb)]))
    tr = [(np.array(r[key]["A"]["traj"]), np.array(r[key]["B"]["traj"])) for r in rows
          if "traj" in r[key]["A"] and "traj" in r[key]["B"]]
    if tr:
        gap = np.array([np.linalg.norm(x[:, :2] - y[:, :2], axis=1).mean() for x, y in tr])
        out["greedy traj gap A vs B: mean m"] = float(gap.mean())
        out["same traj (gap < 0.1 m) %"] = 100 * float(np.mean(gap < 0.1))
    ok = [r for r in rows if "d_wa" in r[key]["A"] and "d_wa" in r[key]["B"]]
    ca = np.array([r[key]["A"]["d_wa"] < r[key]["A"]["d_wb"] for r in ok])
    cb = np.array([r[key]["B"]["d_wb"] < r[key]["B"]["d_wa"] for r in ok])
    out["greedy branch: A correct / B correct %"] = f"{100 * ca.mean():.1f} / {100 * cb.mean():.1f}"
    out["greedy branch: both correct %"] = 100 * float(np.mean(ca & cb))
    out["greedy branch: same branch under both %"] = 100 * float(np.mean(ca != cb))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--exclude-whole", action="store_true", help="去掉 S_B 为 B 整条指令的样本")
    ap.add_argument("--pairs-from", default="", help="只统计与该文件共有的配对（基座与训练后模型对比用）")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.path)]
    if a.pairs_from:
        keep = {json.loads(l)["pair_id"] for l in open(a.pairs_from)}
        rows = [r for r in rows if r["pair_id"] in keep]
    if a.exclude_whole:
        rows = [r for r in rows if not r["suffix_b_whole"]]
    print(f"{len(rows)} pairs, {len({r['fork_id'] for r in rows})} forks")
    for key in ("full", "suffix"):
        print(f"\n== {key} ==")
        for k, v in block(rows, key).items():
            print(f"  {k:42s} {v:.2f}" if isinstance(v, float) else f"  {k:42s} {v}")
    kl = [np.mean([np.mean(x["sym_kl"]) for x in r["kl"]]) for r in rows if r["kl"]]
    per_pos = np.mean([np.mean([x["sym_kl"] for x in r["kl"]], axis=0) for r in rows if r["kl"]], axis=0)
    print(f"\npre-fork symmetric KL: mean {np.mean(kl):.4f}, median {np.median(kl):.4f} "
          f"(per position apos/l0/l1/l2: {' '.join(f'{x:.4f}' for x in per_pos)}) over {len(kl)} pairs")
    blk = [np.mean([x["apos_block_kl"] for x in r["kl"]]) for r in rows if r["kl"] and "apos_block_kl" in r["kl"][0]]
    if blk:
        traj_kl = [np.mean([np.mean(x["sym_kl"][1:]) for x in r["kl"]]) for r in rows if r["kl"]]
        print(f"  apos block-pooled (3×4 cells) KL: mean {np.mean(blk):.4f}; trajectory tokens only (l0-l2): "
              f"mean {np.mean(traj_kl):.4f}")
    lab = [r["label"] for r in rows]
    print(f"labels at t_f: codes differ {100 * np.mean([l['codes_a'] != l['codes_b'] for l in lab]):.1f}%, "
          f"l0 differs {100 * np.mean([l['codes_a'][0] != l['codes_b'][0] for l in lab]):.1f}%, "
          f"apos differs {100 * np.mean([l['apos_a'] != l['apos_b'] for l in lab]):.1f}%")


if __name__ == "__main__":
    main()
