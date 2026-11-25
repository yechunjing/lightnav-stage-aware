"""研究点二工作进展总览图（数据驱动，基座闭环跑完后重新运行即可更新）。

  /home/ubuntu/miniforge3/envs/habitat/bin/python scripts/fig_progress.py
输出 outputs/figs/progress_overview.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
from matplotlib.patches import FancyBboxPatch        # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa import expert as E                           # noqa: E402
from sa.paths import OUT                             # noqa: E402

# ---------------------------------------------------------------- 样式（参考调色板）
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BASE, TRAINED = "#86b6ef", "#1c5cab"          # 同一蓝色阶的两档：基座（浅）→ 训练后（深）
ROUTE_A, ROUTE_B = "#2a78d6", "#eb6834"       # 分类色 1、2：路线 A / B
GOOD, WARN, IDLE = "#0ca30c", "#fab219", "#c3c2b7"
from matplotlib import font_manager as _fm  # noqa: E402
for _f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
    if Path(_f).exists():
        _fm.fontManager.addfont(_f)          # ttc 的第一个字面名为 Noto Sans CJK JP，同样覆盖简体汉字
plt.rcParams.update({
    "font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.unicode_minus": False,
})

ROOT = OUT


def jl(path):
    return [json.loads(l) for l in open(path)] if Path(path).exists() else []


# ---------------------------------------------------------------- 数据
S_val = json.load(open(ROOT / "forks/val_unseen/summary.json"))
S_tr = json.load(open(ROOT / "forks/train/summary.json"))
diag_base = {r["pair_id"]: r for r in jl(ROOT / "diag/val_unseen.jsonl")}
diag_tr = jl(ROOT / "diag/val_unseen_full_coarse_s1000.jsonl")
train_log = jl(ROOT / "train/full_coarse/log.jsonl")
cl_tr = {r["fork_id"]: r for r in jl(ROOT / "closed_loop/val_unseen_full_coarse.jsonl")}
cl_base = {r["fork_id"]: r for r in jl(ROOT / "closed_loop/val_unseen_base.jsonl")}
cl_exp = jl(ROOT / "closed_loop/val_unseen_expert_test.jsonl")


def ell(res, br):
    lp = res[f"lp_g{br}"]
    return np.mean([res[f"apos_soft_{br}"], lp[2]]), np.mean([lp[0], lp[2], lp[3], lp[4]])


def open_loop(rows):
    out = {k: [] for k in ("both_coarse", "both_exact", "greedy_both", "greedy_same")}
    for r in rows:
        A, B = r["full"]["A"], r["full"]["B"]
        ca, ea = ell(A, "a"); cb_, eb_ = ell(A, "b")
        cB, eB = ell(B, "b"); cA, eA = ell(B, "a")
        out["both_coarse"].append(ca > cb_ and cB > cA)
        out["both_exact"].append(ea > eb_ and eB > eA)
        ga = A.get("d_wa", 9) < A.get("d_wb", 9)
        gb = B.get("d_wb", 9) < B.get("d_wa", 9)
        out["greedy_both"].append(ga and gb)
        out["greedy_same"].append(ga != gb)
    return {k: 100 * float(np.mean(v)) for k, v in out.items()}


def kl(rows):
    rows = [r for r in rows if r["kl"]]
    pos = np.mean([np.mean([x["sym_kl"] for x in r["kl"]], axis=0) for r in rows], axis=0)
    return {"apos": float(pos[0]), "traj": float(pos[1:].mean())}


def closed(rows):
    runs = [x for r in rows for x in r["runs"]]
    return {"cfs": 100 * np.mean([r["cfs"] for r in rows]),
            "run": 100 * np.mean([x["correct"] for x in runs]),
            "undec": 100 * np.mean([x["entered"] is None for x in runs]),
            "pdr": 100 * np.mean([x["premature"] for x in runs])}


sub_base = [diag_base[r["pair_id"]] for r in diag_tr if r["pair_id"] in diag_base]
ol_b, ol_t = open_loop(sub_base), open_loop(diag_tr)
kl_b, kl_t = kl(sub_base), kl(diag_tr)
common = sorted(set(cl_base) & set(cl_tr))
cl_b, cl_t = closed([cl_base[k] for k in common]), closed([cl_tr[k] for k in common])
cl_t_all = closed(list(cl_tr.values()))
exp_cfs = 100 * np.mean([r["cfs"] for r in cl_exp])
exp_node = 100 * np.mean([all(x["entered_node"] == x["which"] for x in r["runs"]) for r in cl_exp])
n_base_done, n_cases = len(cl_base), 651

# ---------------------------------------------------------------- 画布
fig = plt.figure(figsize=(17, 12))
gs = fig.add_gridspec(3, 4, height_ratios=[0.95, 1.45, 1.3], hspace=0.36, wspace=0.22,
                      left=0.035, right=0.985, top=0.93, bottom=0.075)
fig.text(0.035, 0.972, "研究点二 · 阶段感知反事实学习：工作进展", fontsize=17, weight="bold", color=INK)
fig.text(0.035, 0.948, f"截至 2026-11-25　基座：LightNav-0（Qwen3-VL-4B）　数据：R2R-CE + FGR2R　"
                       f"代码：stage_aware/", fontsize=10, color=INK2)

# ---------------------------------------------------------------- ① 流程卡片
ax = fig.add_subplot(gs[0, :])
ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
stages = [
    ("① 反事实配对构建", "done", [f"分岔匹配 + FGR2R 前缀/后缀切分",
                              f"train 18,876 / val 5,403 对", "计数与报告表 2-7 一致"]),
    ("② 历史渲染与参考动作", "done", [f"{S_tr['forks']:,} + {S_val['forks']:,} 个有向分岔",
                                f"{S_tr['frames_total'] + S_val['frames_total']:,} 帧（8 GB）",
                                "每步 G_A / G_B 标签 + 分岔时刻 t_f"]),
    ("③ 基座诊断", "done", [f"开环：{len(diag_base):,} 对全量", "闭环框架：专家自检 CFS "
                                                          f"{exp_cfs:.0f}%", "指标定义修正 3 处"]),
    ("④ 阶段感知训练", "done", ["LoRA（33M 参数）第 1 版", f"{len(train_log) * 10:,} 迭代 × 4 样本，约 5.4 h",
                          "分岔偏好 + 共同阶段 KL + 蒸馏"]),
    ("⑤ 评测与消融", "run", ["训练后开环 / 闭环：已完成", f"基座闭环：{n_base_done} / {n_cases}",
                          "消融对照、SR/SPL 复评：待做"]),
]
icon = {"done": ("✓ 完成", GOOD), "run": ("◐ 进行中", WARN), "todo": ("○ 待做", IDLE)}
w, gap = 18.2, 1.75
for i, (title, st, lines) in enumerate(stages):
    x = i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 1), w, 27, boxstyle="round,pad=0,rounding_size=1.2",
                                fc="white", ec=GRID, lw=1))
    ax.add_patch(FancyBboxPatch((x, 26.2), w, 1.8, boxstyle="round,pad=0,rounding_size=0.6",
                                fc=icon[st][1], ec="none"))
    ax.text(x + 1.2, 22.3, title, fontsize=12, weight="bold", color=INK, va="center")
    lab, col = icon[st]
    ax.text(x + w - 1.0, 22.3, lab, fontsize=9.5, color=INK2, va="center", ha="right")
    for j, s in enumerate(lines):
        ax.text(x + 1.2, 16.5 - j * 5.3, s, fontsize=9.6, color=INK2, va="center")
    if i < len(stages) - 1:
        ax.annotate("", xy=(x + w + gap - 0.15, 14.5), xytext=(x + w + 0.15, 14.5),
                    arrowprops=dict(arrowstyle="-|>", color=AXIS, lw=1.2))

# ---------------------------------------------------------------- ② 分岔样本示例
def fork_example(ax_map, ax_img):
    import habitat_sim  # noqa: F401
    from sa import habitat_utils as HU
    rec = next(r for r in jl(ROOT / "forks/val_unseen/forks.jsonl") if r["route_a"] == 280 and r["route_b"] == 3391)
    pr = next(p for p in jl(ROOT / "pairs/val_unseen.jsonl") if p["pair_id"] == rec["pair_ids"][0])
    fr = np.load(ROOT / "forks/val_unseen" / rec["frames"])
    pose, rgb, tf = fr["pose"], fr["rgb"], rec["t_f"]
    sim = HU.make_sim(rec["scene"], depth=False)
    ptsA, _ = HU.route_polyline(sim, pr["path_a"])
    v = np.array(pr["path_a"][rec["va"] - 1])
    tail, _ = HU.route_polyline(sim, [list(v)] + pr["path_b"][rec["vb"]:])
    mpp = 0.05
    tdv = sim.pathfinder.get_topdown_view(mpp, float(pose[0, 1]))
    lb, _ = sim.pathfinder.get_bounds()
    sim.close()

    def px(xz):
        xz = np.atleast_2d(xz)
        return (xz[:, 0] - lb[0]) / mpp, (xz[:, 1] - lb[2]) / mpp

    ax_map.imshow(np.where(tdv, 0.93, 1.0), cmap="gray", vmin=0, vmax=1)
    ax_map.plot(*px(ptsA[:, [0, 2]]), "-", c=ROUTE_A, lw=2, solid_capstyle="round")
    ax_map.plot(*px(tail[:, [0, 2]]), "-", c=ROUTE_B, lw=2, solid_capstyle="round")
    ax_map.plot(*px(pose[: tf + 1, [0, 2]]), "o", ms=2.2, c=INK2)
    ax_map.plot(*px(pose[tf, [0, 2]]), "o", ms=9, mfc="white", mec=INK, mew=1.6)
    ax_map.plot(*px(v[[0, 2]]), "D", ms=7, c=INK, mec="white", mew=1.5)
    allp = np.concatenate([ptsA[:, [0, 2]], tail[:, [0, 2]]])
    x0, y0 = px(allp.min(0) - 1.5); x1, y1 = px(allp.max(0) + 1.5)
    ax_map.set_xlim(x0[0], x1[0]); ax_map.set_ylim(y1[0], y0[0])
    ax_map.set_xticks([]); ax_map.set_yticks([])
    for s in ax_map.spines.values():
        s.set_visible(False)
    ax_map.text(*[c[0] for c in px(pose[tf, [0, 2]])], "   t_f", fontsize=9, color=INK, va="center")
    ax_map.text(*[c[0] for c in px(v[[0, 2]])], "分岔节点 v  ", fontsize=9, color=INK, va="bottom", ha="right")
    ax_map.set_title("俯视图：共享导航历史（黑点）与两条分支", fontsize=10.5, color=INK, loc="left")
    from matplotlib.lines import Line2D
    ax_map.legend([Line2D([], [], c=ROUTE_A, lw=2), Line2D([], [], c=ROUTE_B, lw=2)],
                  ["路线 A（I_A：左转进入等候区）", "分支 B（I_B：右转）"], fontsize=8.5,
                  loc="lower left", frameon=False)

    ax_img.imshow(rgb[tf])
    st = rec["steps"][tf]
    for key, col in (("a", ROUTE_A), ("b", ROUTE_B)):
        W = np.array(rec[f"w_{key}_tf"])
        uv = np.array([q for q in (E.project_point(x, y, E.CAM_H) for x, y, _ in W) if q is not None])
        ax_img.plot(uv[:, 0], uv[:, 1], "-", c=col, lw=2.5, solid_capstyle="round")
        pid = st[f"apos_{key}"]
        if pid <= 1296:
            r, c = divmod(pid - 1, 48)
            ax_img.plot((c + 0.5) * 10, (r + 0.5) * 10, "s", ms=11, mfc="none", mec=col, mew=2.2)
    ax_img.set_xlim(0, 480); ax_img.set_ylim(270, 0); ax_img.axis("off")
    ax_img.set_title("t_f 处第一视角：G_A / G_B 的参考轨迹（线）与可行点标签（方框）",
                     fontsize=10.5, color=INK, loc="left")


ax_map = fig.add_subplot(gs[1, 0])
ax_img = fig.add_subplot(gs[1, 1:3])
fork_example(ax_map, ax_img)

# ---------------------------------------------------------------- ③ 可靠性校验
ax = fig.add_subplot(gs[1, 3])
ax.axis("off")
ax.set_title("流程可靠性校验", fontsize=10.5, color=INK, loc="left")
checks = [
    ("渲染等价", "PSNR 38.0 dB（评测录像自身 JPEG 损失 36.5 dB）"),
    ("HF 打分", "显式 3D 位置编码后与 vLLM 逐 token 一致 95–100%"),
    ("专家轨迹", "与模型实际航点 ADE 中位 5.6 cm"),
    ("可行点标签", "考虑遮挡后与模型 ±1 格一致 60.6% → 76.6%"),
    ("KV 缓存打分", "与整段前向误差 ≤ 0.14（bf16 噪声内）"),
    ("闭环框架", f"专家自检 CFS {exp_cfs:.0f}%（报告原判定仅 {exp_node:.1f}%）"),
]
for i, (k, v_) in enumerate(checks):
    y = 0.9 - i * 0.155
    ax.text(0.0, y, "✓", fontsize=11, color=GOOD, transform=ax.transAxes, va="center", weight="bold")
    ax.text(0.07, y + 0.03, k, fontsize=10, color=INK, transform=ax.transAxes, va="center", weight="bold")
    ax.text(0.07, y - 0.045, v_, fontsize=8.8, color=INK2, transform=ax.transAxes, va="center")


# ---------------------------------------------------------------- ④ 结果（哑铃图：基座 → 训练后）
def dumbbell(ax, rows, title, unit, xlim, note):
    """每行：上方是指标名（↑/↓ 表示越高/越低越好），下方是 基座 → 训练后 的两点。"""
    for i, (name, b, t, better) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.text(xlim[0], y + 0.38, f"{name}  {better}", fontsize=9.5, color=INK, va="center")
        ax.plot([b, t], [y, y], "-", c=AXIS, lw=2, zorder=1)
        ax.scatter([b], [y], s=70, c=BASE, edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.scatter([t], [y], s=70, c=TRAINED, edgecolors=SURFACE, linewidths=2, zorder=3)
        lo, hi = (b, t) if b <= t else (t, b)
        ax.text(lo - (xlim[1] - xlim[0]) * 0.025, y, f"{(b if b <= t else t):.{unit}f}", ha="right",
                va="center", fontsize=8.8, color=INK2)
        ax.text(hi + (xlim[1] - xlim[0]) * 0.025, y, f"{(t if b <= t else b):.{unit}f}", ha="left",
                va="center", fontsize=8.8, color=INK2)
    ax.set_yticks([])
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.5, len(rows) - 0.35)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    ax.text(0, -0.13, note, transform=ax.transAxes, fontsize=8.8, color=INK2, va="top")


ax = fig.add_subplot(gs[2, 0])
dumbbell(ax, [("Both+（粗粒度）", ol_b["both_coarse"], ol_t["both_coarse"], "↑"),
              ("Both+（精确 token）", ol_b["both_exact"], ol_t["both_exact"], "↑"),
              ("贪婪解码双向正确", ol_b["greedy_both"], ol_t["greedy_both"], "↑"),
              ("两指令走同一分支", ol_b["greedy_same"], ol_t["greedy_same"], "↓")],
         f"开环 · t_f 处绑定（%，{len(diag_tr):,} 对）", 1, (15, 80),
         "偏好打分明显提高；实际选择的分支几乎不变")
_y = ax.get_position().y1
fig.legend(handles=[plt.scatter([], [], s=60, c=BASE), plt.scatter([], [], s=60, c=TRAINED)],
           labels=["基座 LightNav-0", "训练后（第 1 版）"], fontsize=9.5, frameon=False,
           loc="lower right", bbox_to_anchor=(0.985, _y + 0.022), ncol=2)

ax = fig.add_subplot(gs[2, 1])
dumbbell(ax, [("可行点 apos", kl_b["apos"], kl_t["apos"], "↓"),
              ("轨迹 token", kl_b["traj"], kl_t["traj"], "↓")],
         "开环 · 分岔前对称 KL（共同阶段）", 2, (0, 1.8),
         "后缀对共同阶段轨迹的干扰减半；对可行点的干扰仍大")

ax = fig.add_subplot(gs[2, 2])
it = np.array([r["iter"] for r in train_log])
bp = np.convolve([r["both_pos"] for r in train_log], np.ones(8) / 8, mode="valid") * 100
ax.plot(it[7:], bp, "-", c=TRAINED, lw=2, solid_capstyle="round")
ax.scatter([it[-1]], [bp[-1]], s=60, c=TRAINED, edgecolors=SURFACE, linewidths=2, zorder=3)
ax.text(it[-1], bp[-1] + 3, f"{bp[-1]:.0f}%", ha="center", fontsize=9, color=INK2)
ax.set_ylim(40, 100); ax.set_xlim(0, it[-1] * 1.04)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_xlabel("迭代（每次 4 个配对样本）", fontsize=9, labelpad=2)
ax.set_title("训练 · 训练批次上的 Both+（%，滑动平均）", fontsize=10.5, color=INK, loc="left")
ax.text(0, -0.2, "训练集上两条指令的偏好方向随训练稳定正确", transform=ax.transAxes, fontsize=8.8, color=INK2, va="top")

ax = fig.add_subplot(gs[2, 3])
dumbbell(ax, [("CFS 双向进入正确分支", cl_b["cfs"], cl_t["cfs"], "↑"),
              ("单次进入正确分支", cl_b["run"], cl_t["run"], "↑"),
              ("未判定（停住 / 徘徊）", cl_b["undec"], cl_t["undec"], "↓"),
              ("PDR 过早偏离", cl_b["pdr"], cl_t["pdr"], "↓")],
         f"闭环 · 同一批 {len(common)} 个分岔（%）", 1, (-5, 100),
         f"基座闭环仅完成 {n_base_done}/{n_cases}，结论待定\n训练后全部 651 例：CFS {cl_t_all['cfs']:.1f}%，PDR {cl_t_all['pdr']:.1f}%")

out = ROOT / "figs"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "progress_overview.png", dpi=130)
print("saved", out / "progress_overview.png", "| closed-loop common cases:", len(common))
