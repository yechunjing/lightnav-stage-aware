"""VLM 探针：给通用 VLM（Qwen3-VL-8B-Instruct）看分岔两条分支的画面与后缀指令，判断它能否选对分支。

  ./run_lightnav.sh scripts/vlm_probe.py --model ../models/Qwen3-VL-8B-Instruct [--limit N] [--frames 4] [--instr suffix|full]
  ./run_lightnav.sh scripts/vlm_probe.py --branches train_syn_raw --suffix-file outputs/branches/train_syn_raw/suffix_gen.jsonl
      # 判别 VLM 生成的后缀（gen_suffix.py）：用于评估生成质量与过滤合成数据

数据：render_branches.py 的输出（outputs/branches/<split>/）与配对（outputs/pairs/<split>.jsonl）。
每个分岔、每条指令（A 的、B 的）、两种呈现顺序（A 作为路线 1 / 路线 2）各前向一次，读取答案位置上 “1” 与 “2”
两个 token 的 logit 差；两种顺序平均以抵消位置偏好。双向正确 = A 的指令判为 A 且 B 的指令判为 B（与窗口诊断同口径）。
输出 outputs/diag/vlm_probe_<tag>.jsonl。

用途：① 判断“后缀 → 分支”的视觉—语言对应是否在通用 VLM 的能力之内（若是，瓶颈在 LightNav 的对齐与数据，
而非这类知识本身）；② 若可靠，可作为反事实数据的指令生成器 / 判别器。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa.paths import OUT, PAIRS  # noqa: E402

PROMPT = ("You are helping a robot follow navigation instructions inside a building. "
          "The robot is approaching an intersection where the route splits. "
          "Below are two short clips showing what the robot would see if it took each route from here.\n")
QUESTION = ("\nThe {what} of the navigation instruction is:\n\"{instr}\"\n"
            "Which route follows this instruction? Answer with a single digit: 1 or 2.")


def build_messages(frames1, frames2, instr, what):
    content = [{"type": "text", "text": PROMPT + "Route 1:"}]
    content += [{"type": "image", "image": Image.fromarray(f)} for f in frames1]
    content += [{"type": "text", "text": "\nRoute 2:"}]
    content += [{"type": "image", "image": Image.fromarray(f)} for f in frames2]
    content += [{"type": "text", "text": QUESTION.format(what=what, instr=instr)}]
    return [{"role": "user", "content": content}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path(__file__).resolve().parents[2] / "models/Qwen3-VL-8B-Instruct"))
    ap.add_argument("--split", default="val_unseen")
    ap.add_argument("--branches", default="", help="outputs/branches/<名称>（默认与 --split 相同）")
    ap.add_argument("--suffix-file", default="", help="gen_suffix.py 的输出；给出时用生成的后缀代替配对中的后缀")
    ap.add_argument("--shard", default="")
    ap.add_argument("--batched", action="store_true", help="每个分岔的 4 个提示一次前向（单卡放得下时更快）")
    ap.add_argument("--frames", type=int, default=4, help="每条分支取几帧（从渲染的 K 帧中均匀取）")
    ap.add_argument("--instr", choices=["suffix", "full"], default="suffix")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--max-memory", default="", help='如 "0:6GiB,1:7GiB"：多卡切分（单卡放不下时）')
    a = ap.parse_args()
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from sa import shard as SH
    root = OUT / "branches" / (a.branches or a.split)
    meta = [json.loads(l) for l in open(root / "branches.jsonl")]
    gen = {}
    if a.suffix_file:
        for l in open(a.suffix_file):
            r = json.loads(l)
            gen[(r["fork_id"], r["side"])] = r["suffix"]
        meta = [m for m in meta if (m["fork_id"], "a") in gen and (m["fork_id"], "b") in gen]
    else:
        pairs = {json.loads(l)["pair_id"]: json.loads(l) for l in open(PAIRS / f"{a.split}.jsonl")}
    if a.limit:
        meta = meta[: a.limit]
    meta = SH.take(meta, a.shard)
    tag = a.tag or f"qwen3vl8b_{a.instr}_f{a.frames}"
    out_path = OUT / "diag" / f"vlm_probe_{tag}{SH.suffix(a.shard)}.jsonl"
    done = {json.loads(l)["fork_id"] for l in open(out_path)} if out_path.exists() else set()

    kw = {"dtype": torch.float16}
    if a.max_memory:
        kw["device_map"] = "auto"
        kw["max_memory"] = {(k if k == "cpu" else int(k)): v for k, v in (x.split(":") for x in a.max_memory.split(","))}
    else:
        kw["device_map"] = {"": 0}
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.model, **kw).eval()
    proc = AutoProcessor.from_pretrained(a.model)
    proc.tokenizer.padding_side = "left"
    tid = [proc.tokenizer.convert_tokens_to_ids(t) for t in ("1", "2")]
    print(f"model loaded; token ids for 1/2: {tid}; {len(meta)} forks, {len(done)} done", flush=True)

    @torch.no_grad()
    def logit_diff(frames1, frames2, instr):
        msgs = build_messages(frames1, frames2, instr, "remaining part" if a.instr == "suffix" else "full text")
        inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors="pt").to(model.device)
        logits = model(**inputs).logits[0, -1].float()
        assert torch.isfinite(logits).all(), "non-finite logits (fp16 overflow?)"
        return float(logits[tid[0]] - logits[tid[1]]), int(inputs["input_ids"].shape[1])

    t0 = time.time()
    with open(out_path, "a") as fo:
        for n, m in enumerate(meta):
            if m["fork_id"] in done:
                continue
            d = np.load(root / f"{m['fork_id']}.npz")
            k = d["a"].shape[0]
            sel = np.unique(np.round(np.linspace(0, k - 1, a.frames)).astype(int))
            fa, fb = d["a"][sel], d["b"][sel]
            if gen:
                instr = {"a": gen[(m["fork_id"], "a")], "b": gen[(m["fork_id"], "b")]}
            else:
                p = pairs[m["pair_id"]]
                instr = {"a": p["suffix_a"], "b": p["suffix_b"]} if a.instr == "suffix" else {"a": p["instr_a"], "b": p["instr_b"]}
            rec = {"fork_id": m["fork_id"], "pair_id": m["pair_id"], "len_after_v": m["len_after_v"], "instr": instr}
            if a.batched:                                       # 4 个提示一次前向（左侧填充，取最后位置）
                what = "remaining part" if a.instr == "suffix" else "full text"
                convs = [build_messages(fa, fb, instr["a"], what), build_messages(fb, fa, instr["a"], what),
                         build_messages(fa, fb, instr["b"], what), build_messages(fb, fa, instr["b"], what)]
                inputs = proc.apply_chat_template(convs, tokenize=True, add_generation_prompt=True, padding=True,
                                                  return_dict=True, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    lg = model(**inputs).logits[:, -1].float()
                assert torch.isfinite(lg).all()
                dd = (lg[:, tid[0]] - lg[:, tid[1]]).tolist()
                ntok = int(inputs["input_ids"].shape[1])
                pre = {"a": (dd[0], dd[1]), "b": (dd[2], dd[3])}
            for which in ("a", "b"):
                if a.batched:
                    d1, d2 = pre[which]
                else:
                    d1, ntok = logit_diff(fa, fb, instr[which])     # 路线 1 = A：>0 表示选 A
                    d2, _ = logit_diff(fb, fa, instr[which])        # 路线 1 = B：<0 表示选 A
                score_a = 0.5 * (d1 - d2)                        # >0：偏向 A（两种顺序平均）
                rec[which] = {"d_order1": round(d1, 3), "d_order2": round(d2, 3), "score_a": round(score_a, 3),
                              "correct": (score_a > 0) == (which == "a")}
            rec["both"] = rec["a"]["correct"] and rec["b"]["correct"]
            rec["n_tokens"] = ntok
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            if n % 25 == 0:
                rows = [json.loads(l) for l in open(out_path)]
                print(f"[{n + 1}/{len(meta)}] both {100 * np.mean([r['both'] for r in rows]):.1f}%  "
                      f"single {100 * np.mean([r[w]['correct'] for r in rows for w in 'ab']):.1f}%  "
                      f"tokens {ntok}  {time.time() - t0:.0f}s", flush=True)
    rows = [json.loads(l) for l in open(out_path)]
    print(f"\n{len(rows)} forks: bidirectional correct {100 * np.mean([r['both'] for r in rows]):.1f}%  "
          f"single {100 * np.mean([r[w]['correct'] for r in rows for w in 'ab']):.1f}%  "
          f"position-consistent {100 * np.mean([(r[w]['d_order1'] > 0) != (r[w]['d_order2'] > 0) for r in rows for w in 'ab']):.1f}%")


if __name__ == "__main__":
    main()
