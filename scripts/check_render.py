"""检查：在 episode 664 记录的位姿上用 habitat_sim 直接渲染，是否与评测时录下的画面一致。

  /home/ubuntu/miniforge3/envs/habitat/bin/python scripts/check_render.py
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa import habitat_utils as HU          # noqa: E402
from sa.paths import LIGHTNAV, WORKSPACE     # noqa: E402

REC = sorted(glob.glob(str(LIGHTNAV / "output/render/fig_task_664/record/run_*/eval/episode_000")))[-1]
POSES = WORKSPACE / "aa_assets_chunjing/图 2-任务示意/素材/poses_ep664.jsonl"


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255 ** 2 / max(mse, 1e-9))


P = [json.loads(l) for l in open(POSES)]
imgs = sorted(glob.glob(f"{REC}/image_*.jpg"))
sim = HU.make_sim(P[0]["scene_id"], depth=False)
rec = [np.asarray(Image.open(p).convert("RGB")) for p in imgs[:20]]
for off in (0, 1):
    vals = [psnr(HU.render(sim, P[t + off]["position"], P[t + off]["rotation_xyzw"])["rgb"], rec[t]) for t in range(0, 18, 3)]
    print(f"pose offset {off}: PSNR vs recorded frames", " ".join(f"{v:.1f}" for v in vals))
# JPEG 自身带来的损失作为参照
r = HU.render(sim, P[0]["position"], P[0]["rotation_xyzw"])["rgb"]
import io
buf = io.BytesIO(); Image.fromarray(r).save(buf, "JPEG", quality=90); j = np.asarray(Image.open(buf))
print(f"JPEG(q=90) round-trip PSNR of a clean render: {psnr(r, j):.1f}")
out = Path(__file__).resolve().parents[1] / "outputs/checks"
out.mkdir(parents=True, exist_ok=True)
Image.fromarray(np.concatenate([r, rec[0]], axis=1)).save(out / "render_vs_recorded_t0.png")
print(f"{len(imgs)} recorded frames; side-by-side saved to {out}/render_vs_recorded_t0.png")
