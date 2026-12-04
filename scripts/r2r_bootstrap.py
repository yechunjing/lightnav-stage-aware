# 完整 episode 的成对 bootstrap：第一个 tag 为对照，在所有 tag 共有的 episode 上重抽样（固定种子 0，1 万次），报告 95% 置信区间。
#   python scripts/r2r_bootstrap.py base v4a v4a_s1 sft_full abl_sft
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'outputs/r2r'


def load(tag):
    files = sorted(glob.glob(str(ROOT / ('val_unseen_r2r_%s.jsonl' % tag))) + glob.glob(str(ROOT / ('val_unseen_r2r_%s.shard*of*.jsonl' % tag))))
    rows = {}
    for f in files:
        for l in open(f):
            r = json.loads(l)
            rows[r['episode_id']] = r
    return rows


tags = sys.argv[1:] or ['base', 'v4a', 'v4a_s1', 'sft_full', 'abl_sft']
data = {t: load(t) for t in tags}
for t in tags:
    print('%s: %d episodes' % (t, len(data[t])))
common = sorted(set.intersection(*[set(d) for d in data.values()]))
print('%d common episodes, 10000 paired bootstrap resamples, seed 0' % len(common))
metrics = [('SR', lambda r: 100 * r['success']), ('SPL', lambda r: 100 * r['spl']), ('nDTW', lambda r: 100 * r['ndtw']), ('steps', lambda r: r['steps'])]
idx = np.random.default_rng(0).integers(0, len(common), size=(10000, len(common)))
for name, fn in metrics:
    base = np.array([fn(data[tags[0]][e]) for e in common])
    print('%s: %s mean %.1f' % (name, tags[0], base.mean()))
    for t in tags[1:]:
        x = np.array([fn(data[t][e]) for e in common])
        d = x - base
        lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        print('  %s: mean %.1f, diff %+.1f [%+.1f, %+.1f]' % (t, x.mean(), d.mean(), lo, hi))
