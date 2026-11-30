"""用通用 VLM（Qwen3-VL-8B-Instruct）为分岔的两条分支生成后缀指令（扩展版数据的第 2 步）。

  ./run_lightnav.sh scripts/gen_suffix.py --branches train_syn_raw [--limit N] [--shard i/n]

输入：render_branches.py 的输出 outputs/branches/<名称>/（每个分支 a / b 的 K 帧）与对应配对文件（几何信息）。
对每个分岔的两条分支各生成一条后缀：VLM 看沿该分支从路口到终点的画面，转向方向由几何给出（不靠 VLM 从画面判断左右），
风格示例取自真实 FGR2R 后缀（train）。贪婪解码，结果确定。
输出 outputs/branches/<名称>/suffix_gen.jsonl：fork_id、side、turn、suffix。
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa import expert as E      # noqa: E402
from sa import shard as SH      # noqa: E402
from sa.paths import OUT, PAIRS  # noqa: E402

PROMPT = """You are writing navigation instructions for a robot inside a building, in the style of the Room-to-Room (R2R) dataset.
The robot has just reached an intersection. The images below show, in order, what the robot sees while following one route from the intersection to its destination.
From the intersection the route {turn}.

Write the remaining part of the instruction for this route, starting from the intersection: which way to go, which room, doorway, furniture or other distinctive landmarks to walk toward, through or past, and exactly where to stop. Use one or two short sentences (at most 30 words). Refer to landmarks that are clearly visible in the images. Do not mention images, frames or the robot.

Examples of the style (from other buildings):
{examples}

Instruction for this route:"""

TURN_TEXT = {"straight": "continues roughly straight ahead", "left": "turns left", "right": "turns right",
             "slight_left": "bears slightly left", "slight_right": "bears slightly right", "around": "turns around (goes back the way the robot came)"}


def turn_class(prev, v, nxt):
    """路口处的转向：进入方向 prev→v，离开方向 v→nxt（世界坐标 x, z）。"""
    phi_in = math.atan2(v[2] - prev[2], v[0] - prev[0])
    x, y = E.ego(np.array([v[0], v[2]]), phi_in, np.array([nxt[0], nxt[2]]))
    ang = math.degrees(math.atan2(y, x))          # >0：左
    if abs(ang) < 20:
        return "straight", ang
    if abs(ang) > 135:
        return "around", ang
    if abs(ang) < 45:
        return ("slight_left" if ang > 0 else "slight_right"), ang
    return ("left" if ang > 0 else "right"), ang


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path(__file__).resolve().parents[2] / "models/Qwen3-VL-8B-Instruct"))
    ap.add_argument("--branches", default="train_syn_raw", help="outputs/branches/<名称>，配对文件 outputs/pairs/<名称>.jsonl")
    ap.add_argument("--pairs", default="", help="配对文件名（默认与 --branches 相同；val 用 val_unseen）")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--n-examples", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="")
    ap.add_argument("--max-new-tokens", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--skip-around", action="store_true", help="跳过 B 为掉头（|转角| > 135°）的分支")
    ap.add_argument("--max-memory", default="", help='如 "0:6GiB,1:6GiB,2:7GiB"：多卡切分（单卡放不下时）')
    a = ap.parse_args()
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    root = OUT / "branches" / a.branches
    meta = [json.loads(l) for l in open(root / "branches.jsonl")]
    meta = SH.take(meta[: a.limit] if a.limit else meta, a.shard)
    pairs = {json.loads(l)["pair_id"]: json.loads(l) for l in open(PAIRS / f"{a.pairs or a.branches}.jsonl")}
    ex_pool = [json.loads(l)["suffix_a"] for l in open(PAIRS / "train.jsonl")]
    ex_pool = [s for s in ex_pool if 5 <= len(s.split()) <= 30]
    out_path = root / f"suffix_gen{SH.suffix(a.shard)}.jsonl"
    done, a_cache = set(), {}          # a_cache：同一决策点 (route_a, va) 的 A 分支只生成一次
    if out_path.exists():
        for l in open(out_path):
            r = json.loads(l)
            done.add((r["fork_id"], r["side"]))
            if r["side"] == "a" and "akey" in r:
                a_cache[r["akey"]] = r

    kw = {"dtype": torch.float16, "device_map": {"": 0}}
    if a.max_memory:
        kw.update(device_map="auto", max_memory={(k if k == "cpu" else int(k)): v for k, v in (x.split(":") for x in a.max_memory.split(","))})
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.model, **kw).eval()
    proc = AutoProcessor.from_pretrained(a.model)
    proc.tokenizer.padding_side = "left"

    # 待生成任务；同一决策点 (route_a, va) 的 A 分支只生成一次，其余分支复制
    tasks, copies = [], collections.defaultdict(list)
    for m in meta:
        p = pairs[m["pair_id"]]
        va, vb = p["va"], p["vb"]
        prev, v = p["path_a"][va - 2], p["path_a"][va - 1]
        nxt = {"a": p["path_a"][va] if va < len(p["path_a"]) else None, "b": p["path_b"][vb] if vb < len(p["path_b"]) else None}
        akey = f"{p['route_a']}-v{va}"
        if a.skip_around and nxt["b"] is not None and turn_class(prev, v, nxt["b"])[0] == "around":
            continue                                  # 掉头分支：真实分岔中仅 1–2%，合成中占 32%，且接近路口时不在视野内
        for side in ("a", "b"):
            if (m["fork_id"], side) in done or nxt[side] is None:
                continue
            if side == "a":
                if akey in a_cache:
                    copies[akey].append(m["fork_id"])
                    continue
                if akey in copies:                       # 已排入任务，等生成后复制
                    copies[akey].append(m["fork_id"])
                    continue
                copies[akey] = []
            turn, ang = turn_class(prev, v, nxt[side])
            tasks.append({"fork_id": m["fork_id"], "side": side, "turn": turn, "turn_deg": round(ang, 1),
                          "akey": akey if side == "a" else None})
    print(f"{len(meta)} branches, {len(done)} sides done, {len(tasks)} generations to run (batch {a.batch})", flush=True)

    def write_copies(fo, akey):
        for fid in copies.pop(akey, []):
            fo.write(json.dumps({**a_cache[akey], "fork_id": fid}, ensure_ascii=False) + "\n")

    t0 = time.time()
    with open(out_path, "a") as fo:
        for akey in [k for k in copies if k in a_cache]:
            write_copies(fo, akey)
        for b0 in range(0, len(tasks), a.batch):
            batch = tasks[b0:b0 + a.batch]
            convs = []
            for t in batch:
                d = np.load(root / f"{t['fork_id']}.npz")
                k = d[t["side"]].shape[0]
                sel = np.unique(np.round(np.linspace(0, k - 1, a.frames)).astype(int))
                rng = random.Random(f"{a.seed}-{t['fork_id']}-{t['side']}")
                examples = "\n".join(f'- "{s}"' for s in rng.sample(ex_pool, a.n_examples))
                text = PROMPT.format(turn=TURN_TEXT[t["turn"]], examples=examples)
                content = [{"type": "image", "image": Image.fromarray(f)} for f in d[t["side"]][sel]] + [{"type": "text", "text": text}]
                convs.append([{"role": "user", "content": content}])
            inputs = proc.apply_chat_template(convs, tokenize=True, add_generation_prompt=True, padding=True,
                                              return_dict=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False, repetition_penalty=1.05)
            outs = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for t, s in zip(batch, outs):
                rec = {k: v for k, v in t.items() if v is not None}
                rec["suffix"] = s.strip().strip('"').strip()
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if t["side"] == "a":
                    a_cache[t["akey"]] = rec
                    write_copies(fo, t["akey"])
            fo.flush()
            if (b0 // a.batch) % 10 == 0:
                print(f"[{b0 + len(batch)}/{len(tasks)}] {time.time() - t0:.0f}s  {batch[-1]['fork_id']}/{batch[-1]['side']}: "
                      f"{outs[-1].strip()[:100]}", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
