"""检查：KV 缓存打分 / 解码与整段前向（score、greedy_tf）一致。用 val_unseen 路线 280 的渲染历史。

  ./run_lightnav.sh scripts/check_cached.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa import lightnav_model as M     # noqa: E402
from sa.paths import OUT               # noqa: E402

root = OUT / "forks" / "val_unseen"
rec = next(json.loads(l) for l in open(root / "forks.jsonl") if json.loads(l)["route_a"] == 280)
pair = next(json.loads(l) for l in open(OUT / "pairs/val_unseen.jsonl") if json.loads(l)["pair_id"] == rec["pair_ids"][0])
rgb = np.load(root / rec["frames"])["rgb"]
engine, bundle = M.load_engine("hf")
tok = bundle.tokenizer
allowed = M.allowed_ids(engine)
video_all = M.frames_to_tensor(list(rgb), bundle)
for t in (5, rec["t_f"]):
    st = rec["steps"][t]
    ans = {"apos": st["apos_a"], "opos": st["opos_a"], "act_l0": st["codes_a"][0], "act_l1": st["codes_a"][1], "act_l2": st["codes_a"][2]}
    video = video_all[: t + 1]
    torch.cuda.synchronize(); t0 = time.time()
    full = M.score(engine, video, pair["instr_a"], M.action_text(ans))
    torch.cuda.synchronize(); t1 = time.time()
    ps = M.encode_prompt(engine, video, pair["instr_a"])
    torch.cuda.synchronize(); t2 = time.time()
    lp, _ = M.continue_logprobs(engine, ps, M.action_token_ids(tok, ans))
    lp2, _ = M.continue_logprobs(engine, ps, M.action_token_ids(tok, ans))      # 缓存裁剪后可重复使用
    g = M.greedy_cached(engine, ps, allowed)
    torch.cuda.synchronize(); t3 = time.time()
    gt = M.greedy_tf(engine, video, pair["instr_a"])
    print(f"t={t} prompt_len={ps.p0}  full-forward {t1 - t0:.2f}s  prompt {t2 - t1:.2f}s  2×continue+greedy {t3 - t2:.2f}s")
    print("  full   ", np.round(full.token_logprobs, 3).tolist())
    print("  cached ", np.round(lp, 3).tolist(), " repeat", np.round(lp2, 3).tolist())
    print("  greedy cached ", tok.decode(g), " | greedy_tf ", M.action_text(gt) if gt else gt, " | label ", M.action_text(ans))
