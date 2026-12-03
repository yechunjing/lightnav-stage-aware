"""阶段 3：阶段感知训练（LoRA）。在 lightnav 环境中运行。

  ./run_lightnav.sh scripts/train.py --tag full --w-sft 1 --w-branch 1 --w-shared 0.2 --w-anchor 1

每次迭代取一个有向分岔与一组指令对 (I_A, I_B)：
  分岔监督步 t_w（--fork-step tf：t_w = t_f；window：t_w ~ U[t_f, t_v]，配合 --variant _neutral 的中性历史）：
    L_sft    = 两条指令下各自正确参考动作的逐 token 交叉熵（5 个 token）
    L_branch = softplus(m − Δ_A) + softplus(m − Δ_B)，Δ 为 G 的长度归一化对数似然差
    --g-tokens exact4：G = apos + 3 个轨迹 token 的精确 token（报告定义）
    --g-tokens coarse：apos 取标签 ±1 格邻域的概率质量，轨迹只取第 0 级码字（不拟合细粒度标签偏差）
  共同阶段 t_s ∈ T_s = {t < min(t_f − Δ, t_same)}（随机取一步，以共同参考动作 teacher forcing）：
    L_shared = ½[KL(sg(p^A) ‖ p^B) + KL(sg(p^B) ‖ p^A)]（apos 与 3 个轨迹 token 位置）
    L_anchor = KL(p_base ‖ p_θ)（I_A 下 5 个位置；LoRA 关闭即为基座，用来替代原始导航监督——
               LightNav-0 未公开训练数据，直接用专家标签做全程 SFT 会改变模型自身的细粒度 token 偏好）
权重为 0 的项不计算（对应消融配置）。视觉编码器冻结，只训练语言模型上的 LoRA。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa import lightnav_model as M          # noqa: E402
from sa import lora as L                    # noqa: E402
from sa.paths import OUT                    # noqa: E402
from sa.train_data import DaggerSet, ForkSet, FullRouteSet, MixForkSet, answer, neighbours   # noqa: E402

G_POS = [0, 2, 3, 4]       # apos, l0, l1, l2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--w-sft", type=float, default=1.0)
    ap.add_argument("--w-branch", type=float, default=1.0)
    ap.add_argument("--w-shared", type=float, default=0.2)
    ap.add_argument("--w-anchor", type=float, default=1.0)
    ap.add_argument("--w-full-anchor", type=float, default=0.0,
                    help="完整路线（含接近终点与停止步）上向基座蒸馏的权重（第 4 版；需要 gen_full.py 的数据）")
    ap.add_argument("--w-dagger", type=float, default=0.0, help="反事实 DAgger 状态上的 SFT 权重（需 --dagger）")
    ap.add_argument("--dagger", default="", help="closed_loop.py --record 的结果文件（glob，可逗号分隔多个）")
    ap.add_argument("--dagger-max-dev", type=float, default=2.0)
    ap.add_argument("--dagger-min-remain", type=float, default=0.0, help="丢弃离终点（沿路线）不足该值的 DAgger 状态（m）")
    ap.add_argument("--full-tail", type=int, default=15)
    ap.add_argument("--full-tail-prob", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--g-tokens", choices=["exact4", "coarse"], default="exact4")
    ap.add_argument("--sft-tokens", choices=["same", "full"], default="same",
                    help="分岔监督步上的 SFT 覆盖哪些位置。same：与 --g-tokens 相同（coarse 时只有 apos 邻域与 l0）；"
                         "full：apos 邻域 + l0 + l1 + l2（细粒度码字决定何时转弯，第 3 版）")
    ap.add_argument("--delta", type=int, default=5)
    ap.add_argument("--variant", default="", help='""：沿 A 的历史；"_neutral"：中性历史')
    ap.add_argument("--fork-step", choices=["tf", "window"], default="tf",
                    help="分岔监督位置：只在 t_f（第 1 版）或 [t_f, t_v] 窗口内随机一步（第 2 版）")
    ap.add_argument("--max-tf", type=int, default=120, help="跳过 t_f 过大的样本（显存）")
    ap.add_argument("--split-weights", default="", help="--split 为逗号分隔的多个 split 时的抽样权重（默认等权）；"
                                                         "完整路线蒸馏用第一个 split 的 _full 数据")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    # 多卡（torchrun）：每卡各取一部分样本，优化器更新前对 LoRA 梯度求和（不用 DDP 包装：
    # 每个样本有多次前向后才反传）。总样本数仍为 accum，梯度除以 accum，与单卡语义相同。
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    if world > 1:
        import torch.distributed as dist
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        dist.init_process_group("nccl")
    is_main = rank == 0
    n_local = len(range(rank, a.accum, world))              # 本卡每次迭代的样本数
    dseed = a.seed + 1000 * rank                             # 各卡数据抽样种子不同

    out = OUT / "train" / a.tag
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
        json.dump({**vars(a), "dtype": M.DTYPE_NAME, "world_size": world}, open(out / "args.json", "w"), indent=1)
    torch.manual_seed(a.seed)

    splits = a.split.split(",")
    sets = [ForkSet(sp, delta=a.delta, max_tf=a.max_tf, seed=dseed + 13 * i, variant=a.variant, fork_step=a.fork_step)
            for i, sp in enumerate(splits)]
    if len(sets) == 1:
        data = sets[0]
    else:
        w = [float(x) for x in a.split_weights.split(",")] if a.split_weights else [1.0] * len(sets)
        data = MixForkSet(sets, w, seed=dseed)
        print("fork sets: " + ", ".join(f"{sp} {len(st)} (w {x})" for sp, st, x in zip(splits, sets, w)), flush=True)
    full = FullRouteSet(splits[0], tail=a.full_tail, tail_prob=a.full_tail_prob, seed=dseed) if a.w_full_anchor > 0 else None
    dag = None
    if a.w_dagger > 0:
        import glob as _glob
        files = sorted(f for g in a.dagger.split(",") for f in _glob.glob(g))
        dag = DaggerSet(files, pair_splits=splits, max_dev=a.dagger_max_dev, seed=dseed, min_remain=a.dagger_min_remain)
        print(f"dagger: {len(files)} files, {len(dag)} / {dag.n_all} states (dev ≤ {a.dagger_max_dev}, remain ≥ {a.dagger_min_remain})", flush=True)
    engine, bundle = M.load_engine("hf")
    model = bundle.model
    names = L.add_lora(model, r=a.rank, alpha=a.alpha, dropout=a.dropout)
    params = L.lora_parameters(model)
    if world > 1:                                            # 各卡 LoRA 初值一致：以 0 号卡为准
        for prm in params:
            dist.broadcast(prm.data, 0)
        print(f"[rank {rank}/{world}] {n_local} samples per iteration", flush=True)
    print(f"LoRA on {len(names)} linear layers, {sum(p.numel() for p in params) / 1e6:.1f}M trainable params; "
          f"{len(data)} forks", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    # fp16（V100）下激活梯度可能下溢，用动态损失缩放；bf16 / fp32 下 scaler 不起作用
    scaler = torch.amp.GradScaler("cuda", enabled=M.DTYPE == torch.float16)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(i, a.iters) / a.iters)))
    dev = bundle.device
    apos_id = torch.tensor([bundle.tokenizer.convert_tokens_to_ids(f"<apos_{k}>") for k in range(1300)], device=dev)

    def g_terms(lp, tok, ans):
        """G 中各项的 log p：exact4 → [apos, l0, l1, l2]；coarse → [log P(apos ∈ N(label)), l0]。"""
        if a.g_tokens == "exact4":
            return tok[G_POS]
        soft = torch.logsumexp(lp[0, apos_id[neighbours(ans["apos"])]], 0)
        return torch.stack([soft, tok[2]])

    def answer_lp(video, instr, ans):
        """(5, V) 的 log 分布与 5 个目标 token 的 log p；只在答案位置计算 logits。"""
        sample = M.build_sample(video, instr, bundle, answer=M.action_text(ans))
        fwd, labels = M._forward_inputs(engine, sample)
        pos = (labels != -100).nonzero(as_tuple=False).flatten()[:5]
        out_ = model(**fwd, logits_to_keep=(pos - 1).to(dev), use_cache=False)
        lp = torch.log_softmax(out_.logits[0].float(), -1)
        tgt = labels[pos].to(dev)
        return lp, lp.gather(1, tgt[:, None]).squeeze(1)

    log_f = open(out / "log.jsonl", "a") if is_main else open(os.devnull, "w")
    agg, t0 = {}, time.time()

    def add(k, v):
        agg.setdefault(k, []).append(float(v))

    for it in range(a.iters):
        for _ in range(n_local):
            s = data.sample()
            f, p = s.fork, s.pair
            hi = max(s.t_w, s.t_s or 0)
            video_all = M.frames_to_tensor(list(data.frames(s.frames)[: hi + 1]), bundle)
            st = f["steps"][s.t_w]

            # ---- 分岔时刻：两条指令各自一侧，分别反传以控制显存
            if a.w_sft > 0 or a.w_branch > 0:
                video = video_all[: s.t_w + 1]
                for side, instr, opos in (("a", p["instr_a"], st["opos_a"]), ("b", p["instr_b"], st["opos_b"])):
                    other = "b" if side == "a" else "a"
                    ans_c, ans_w = answer(st, side, opos), answer(st, other, opos)
                    lp_c, tok_c = answer_lp(video, instr, ans_c)
                    g_c = g_terms(lp_c, tok_c, ans_c)
                    if a.sft_tokens == "full":
                        soft = torch.logsumexp(lp_c[0, apos_id[neighbours(ans_c["apos"])]], 0)
                        nll = -torch.stack([soft, tok_c[2], tok_c[3], tok_c[4]]).mean()
                    else:
                        nll = -tok_c.mean() if a.g_tokens == "exact4" else -g_c.mean()
                    loss = a.w_sft * nll
                    add(f"nll_{side}", nll.item())
                    if a.w_branch > 0:
                        lp_w, tok_w = answer_lp(video, instr, ans_w)
                        d = g_c.mean() - g_terms(lp_w, tok_w, ans_w).mean()
                        loss = loss + a.w_branch * F.softplus(a.margin - d)
                        add(f"delta_{side}", d.item())
                    scaler.scale(loss / a.accum).backward()

            # ---- 共同阶段
            if s.t_s is not None and (a.w_shared > 0 or a.w_anchor > 0):
                video = video_all[: s.t_s + 1]
                ss = f["steps"][s.t_s]
                lpA, _ = answer_lp(video, p["instr_a"], answer(ss, "a", ss["opos_a"]))
                loss = 0.0
                if a.w_anchor > 0:
                    with torch.no_grad(), L.lora_disabled(model):
                        lp0, _ = answer_lp(video, p["instr_a"], answer(ss, "a", ss["opos_a"]))
                    kl0 = (lp0.exp() * (lp0 - lpA)).sum(-1).mean()
                    loss = loss + a.w_anchor * kl0
                    add("anchor_kl", kl0.item())
                if a.w_shared > 0:
                    lpB, _ = answer_lp(video, p["instr_b"], answer(ss, "a", ss["opos_b"]))
                    la, lb = lpA[G_POS], lpB[G_POS]
                    kab = (la.detach().exp() * (la.detach() - lb)).sum(-1).mean()
                    kba = (lb.detach().exp() * (lb.detach() - la)).sum(-1).mean()
                    sym = 0.5 * (kab + kba)
                    loss = loss + a.w_shared * sym
                    add("shared_kl", sym.item())
                if torch.is_tensor(loss):
                    scaler.scale(loss / a.accum).backward()
            # ---- 完整路线：向基座蒸馏（保留停止与路线跟随行为）
            if full is not None:
                r, instr, t, fpath = full.sample()
                st_r = r["steps"][t]
                ans = {"apos": st_r["apos"], "opos": st_r["opos"], "act_l0": st_r["codes"][0],
                       "act_l1": st_r["codes"][1], "act_l2": st_r["codes"][2]}
                video = M.frames_to_tensor(list(data.frames(fpath)[: t + 1]), bundle)
                lpF, _ = answer_lp(video, instr, ans)
                with torch.no_grad(), L.lora_disabled(model):
                    lp0, _ = answer_lp(video, instr, ans)
                klF = (lp0.exp() * (lp0 - lpF)).sum(-1).mean()
                scaler.scale(a.w_full_anchor * klF / a.accum).backward()
                add("full_anchor_kl", klF.item())
                add("full_tail", float(len(r["steps"]) - t <= a.full_tail))
            # ---- 反事实 DAgger：策略自己到达的状态上，朝指令对应分支的专家动作（SFT，可行点 3×3 邻域 + l0 + l1 + l2）
            if dag is not None:
                d = dag.sample()
                videoD = M.frames_to_tensor(dag.video(d["parts"]), bundle)
                lpD, tokD = answer_lp(videoD, d["instr"], d["ans"])
                softD = torch.logsumexp(lpD[0, apos_id[neighbours(d["ans"]["apos"])]], 0)
                nllD = -torch.stack([softD, tokD[2], tokD[3], tokD[4]]).mean()
                scaler.scale(a.w_dagger * nllD / a.accum).backward()
                add("dagger_nll", nllD.item())
                add("dagger_stop", float(d["ans"]["apos"] == 1299))
            add("t_f", s.t_f)
            add("t_w_minus_tf", s.t_w - s.t_f)

        if world > 1:                                        # 梯度求和（损失已按总 accum 归一化）
            for prm in params:
                if prm.grad is None:
                    prm.grad = torch.zeros_like(prm)
                dist.all_reduce(prm.grad, op=dist.ReduceOp.SUM)
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        opt.zero_grad(set_to_none=True)
        add("grad_norm", gn.item())
        if scaler.is_enabled():
            add("loss_scale", scaler.get_scale())

        if (it + 1) % a.log_every == 0:
            row = {"iter": it + 1, "lr": sched.get_last_lr()[0], "sec_per_iter": (time.time() - t0) / a.log_every,
                   "mem_gb": torch.cuda.max_memory_allocated() / 2**30}
            row.update({k: float(np.mean(v)) for k, v in agg.items()})
            if "delta_a" in agg:
                row["both_pos"] = float(np.mean([x > 0 and y > 0 for x, y in zip(agg["delta_a"], agg["delta_b"])]))
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            if is_main:
                print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            agg, t0 = {}, time.time()
        if is_main and ((it + 1) % a.save_every == 0 or it + 1 == a.iters):
            L.save_lora(model, out / f"lora_{it + 1}.pt", {"r": a.rank, "alpha": a.alpha, "iter": it + 1, "args": vars(a)})
    if world > 1:
        if os.environ.get("SA_DDP_CHECK"):                   # 调试：各卡 LoRA 参数应完全一致
            print(f"[rank {rank}] param checksum {sum(float(prm.detach().double().sum()) for prm in params):.10e}", flush=True)
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
