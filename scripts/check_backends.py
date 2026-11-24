"""阶段 0 检查：HF 后端与 vLLM 后端在相同输入下是否给出相同输出。

数据：LightNav-0 在 episode 664 上闭环运行时录下的逐步画面（image_*.jpg）与服务端输出（actions.json）。
画面经 JPEG 存储，与服务端当时看到的原始帧略有差异，因此“离线 vLLM vs 服务端记录”只作参考；
关键比较是两个后端在 **同一份离线帧** 上的输出。

用法（显存不足以同时加载两个后端，分两次运行）：
    ./run_lightnav.sh scripts/check_backends.py --backend vllm_local
    ./run_lightnav.sh scripts/check_backends.py --backend hf
第二次运行会读取第一次的结果，额外计算 HF teacher-forced 下 vLLM 输出 token 的对数概率与 argmax 一致率。
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa import lightnav_model as M      # noqa: E402
from sa.paths import LIGHTNAV, OUT       # noqa: E402

REC = sorted(glob.glob(str(LIGHTNAV / "output/render/fig_task_664/record/run_*/eval/episode_000")))[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=["hf", "vllm_local"])
    ap.add_argument("--steps", default="all", help="'all' 或逗号分隔的步号")
    a = ap.parse_args()

    acts = json.load(open(Path(REC) / "actions.json"))
    instruction = acts[0]["instruction"]
    frames = [np.asarray(Image.open(p).convert("RGB")) for p in sorted(glob.glob(f"{REC}/image_*.jpg"))]
    n = min(len(acts), len(frames))
    steps = list(range(n)) if a.steps == "all" else [int(s) for s in a.steps.split(",")]

    engine, bundle = M.load_engine(a.backend)
    video_all = M.frames_to_tensor(frames[:n], bundle)

    out_dir = OUT / "checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    prev = {}
    vfile = out_dir / "backend_vllm_local.json"
    if a.backend == "hf" and vfile.exists():
        prev = {r["step"]: r for r in json.load(open(vfile))}

    rows = []
    t0 = time.time()
    for t in steps:
        video = video_all[: t + 1]
        text = M.greedy(engine, video, instruction)
        row = {"step": t, "text": text, "server": acts[t]["raw_text"]}
        if a.backend == "hf":
            row["tf_greedy"] = M.action_text(M.greedy_tf(engine, video, instruction)) if True else ""
        if a.backend == "hf" and t in prev:
            ref = M.parse_action(prev[t]["text"])
            if ref is not None:
                sc = M.score(engine, video, instruction, M.action_text(ref))
                row["vllm_text"] = prev[t]["text"]
                row["tf_logprobs_of_vllm"] = sc.token_logprobs
                row["tf_argmax_equals_vllm"] = [int(x == y) for x, y in zip(sc.argmax_tokens, sc.target_tokens)]
        rows.append(row)
        if t % 10 == 0:
            print(f"[{a.backend}] step {t}/{n}  {time.time() - t0:.0f}s  {text}", flush=True)

    json.dump(rows, open(out_dir / f"backend_{a.backend}.json", "w"), indent=1)

    def act(s):
        return M.parse_action(s) or {}

    same_server = np.mean([act(r["text"]) == act(r["server"]) for r in rows])
    print(f"\n[{a.backend}] 与服务端记录完全一致的步：{same_server:.1%}（{len(rows)} 步）")
    if a.backend == "hf" and prev:
        both = [r for r in rows if "vllm_text" in r]
        same = np.mean([act(r["text"]) == act(r["vllm_text"]) for r in both])
        per_slot = np.mean([r["tf_argmax_equals_vllm"] for r in both], axis=0)
        print(f"[hf] LightNav 自带 HF generate 与离线 vLLM 完全一致的步：{same:.1%}（{len(both)} 步）")
        same_tf = np.mean([act(r["tf_greedy"]) == act(r["vllm_text"]) for r in both])
        print(f"[hf] 显式 3D 位置的前向贪婪解码与离线 vLLM 完全一致的步：{same_tf:.1%}")
        print("[hf] teacher-forced argmax 与 vLLM token 一致率（apos, opos, l0, l1, l2）：",
              " ".join(f"{x:.1%}" for x in per_slot))
        print("[hf] vLLM token 的平均 log p：",
              " ".join(f"{x:.3f}" for x in np.mean([r['tf_logprobs_of_vllm'] for r in both], axis=0)))


if __name__ == "__main__":
    main()
