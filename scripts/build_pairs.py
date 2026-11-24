"""构建路线分岔反事实配对（构建流程第 ①–③ 步），输出指令级配对样本。

用法（任意含 python ≥ 3.9 的环境，无额外依赖）：
    python scripts/build_pairs.py --split val_unseen
    python scripts/build_pairs.py --split train

输出：
    outputs/pairs/<split>.jsonl        每行一个指令级配对样本
    outputs/pairs/<split>_summary.json 表 2-7 对应的计数

一个样本固定“提供前缀与导航历史”的一方为 A：
    I_A = A 的原始指令（= 前缀 P + A 自己的后缀 S_A）
    I_B = P ⊕ S_B（S_B 取自 B 的某条指令）
同一路线对在两个方向上都尝试构造。
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa import fgr2r as F                       # noqa: E402
from sa.paths import PAIRS                      # noqa: E402
from sa.routes import find_forks, load_routes, path_length   # noqa: E402

ANGLE_MIN = 45.0


def norm_text(s: str) -> str:
    return " ".join(s.lower().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val_unseen")
    a = ap.parse_args()

    routes = load_routes(a.split)
    fg = F.load_fgr2r(a.split)
    forks = find_forks(routes)
    turn = [f for f in forks if f.angle >= ANGLE_MIN]

    # FGR2R 第 i 条指令 → R2R-CE episode（按指令文本匹配）
    ep_of = {}
    miss_ep = 0
    for tid, r in routes.items():
        if tid not in fg:
            continue
        by_text = {norm_text(e["instruction"]): e for e in r.episodes}
        for i, txt in enumerate(fg[tid]["instructions"]):
            e = by_text.get(norm_text(txt))
            if e is None:
                miss_ep += 1
            else:
                ep_of[(tid, i)] = e

    stat = collections.Counter()
    PAIRS.mkdir(parents=True, exist_ok=True)
    out = open(PAIRS / f"{a.split}.jsonl", "w")
    ok_route_pairs = 0
    for f in turn:
        good = False
        for d, (ta, va, tb, vb) in enumerate(((f.a, f.va, f.b, f.vb), (f.b, f.vb, f.a, f.va))):
            if ta not in fg or tb not in fg:
                stat["no_fgr2r"] += 1
                continue
            A, B = F.parse(fg[ta]), F.parse(fg[tb])
            pre = [(i, F.prefix_ok(s, v, va)) for i, (s, v) in enumerate(A)]
            pre = [(i, k) for i, k in pre if k is not None]
            suf = [(j, F.suffix_ok(s, v, vb)) for j, (s, v) in enumerate(B)]
            suf = [(j, k) for j, k in suf if k is not None]
            stat["inst_pairs_rule"] += len(pre) * len(suf)       # 表 2-7 的计数口径
            good |= bool(pre and suf)
            for i, ki in pre:
                ea = ep_of.get((ta, i))
                sa_ = F.split_text(fg[ta]["instructions"][i], A[i][0], ki)
                for j, kj in suf:
                    eb = ep_of.get((tb, j))
                    if kj == 0:                    # B 的首条子指令即覆盖分支边：后缀为 B 的整条指令
                        sb_ = F.Split("", fg[tb]["instructions"][j].strip())
                    else:
                        sb_ = F.split_text(fg[tb]["instructions"][j], B[j][0], kj)
                    if ea is None or eb is None:
                        stat["drop_no_episode"] += 1
                        continue
                    if sa_ is None or sb_ is None:
                        stat["drop_text_align"] += 1
                        continue
                    stat["written"] += 1
                    stat["suffix_whole"] += kj == 0
                    rec = {
                        "pair_id": f"{a.split}-{ta}-{tb}-v{va}-{i}{j}",
                        "split": a.split, "scene": f.scene,
                        "route_a": ta, "route_b": tb, "va": va, "vb": vb,
                        "angle": round(f.angle, 2), "shared_edges": f.shared_edges,
                        "len_start_to_v": round(path_length(routes[ta].path, va), 3),
                        "episode_a": ea["episode_id"], "episode_b": eb["episode_id"],
                        "instr_a": fg[ta]["instructions"][i].strip(),
                        "prefix": sa_.prefix, "suffix_a": sa_.suffix, "suffix_b": sb_.suffix,
                        "instr_b": F.join(sa_.prefix, sb_.suffix),
                        "suffix_b_whole": kj == 0,
                        "path_a": routes[ta].path, "path_b": routes[tb].path,
                        "goal_a": ea["goal"], "goal_b": eb["goal"],
                        "start_position": ea["start_position"], "start_rotation": ea["start_rotation"],
                    }
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        ok_route_pairs += good
    out.close()

    summary = {
        "split": a.split,
        "paths": len(routes),
        "episodes": sum(len(r.episodes) for r in routes.values()),
        "fork_route_pairs": len(forks),
        "turn_route_pairs_ge45": len(turn),
        "constructible_route_pairs": ok_route_pairs,
        "instruction_pairs": stat["inst_pairs_rule"],
        "written_samples": stat["written"],
        "samples_suffix_b_whole_instruction": stat["suffix_whole"],
        "dropped_no_episode": stat["drop_no_episode"],
        "dropped_text_align": stat["drop_text_align"],
        "fgr2r_instructions_without_episode": miss_ep,
    }
    (PAIRS / f"{a.split}_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
