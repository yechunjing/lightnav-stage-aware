"""FGR2R 子指令对齐标注：前缀与后缀切分（构建流程第 ② 步）。

规则（与表 2-7 的统计一致）：
  - 分支边为 v→v'，即节点 vi → vi+1（1-based）；
  - 切分点 k = 首个覆盖分支边的子指令（区间 [s, e] 满足 s ≤ vi 且 e ≥ vi+1）；
  - 前缀方：k > 0，且前缀最后一条子指令不含 turn / left / right；
  - 后缀方：存在这样的 k 即可，后缀为第 k 条及之后的子指令。

FGR2R 的子指令是小写、词形还原后的词序列（如 chairs → chair），因此用序列对齐把切分点映射回
原始指令字符串，前缀与后缀都取原文片段，保持大小写与标点。
"""

from __future__ import annotations

import ast
import difflib
import json
import re
from dataclasses import dataclass

from .paths import FGR2R

TURN = re.compile(r"\b(turn|left|right)\b")
WORD = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")


def load_fgr2r(split: str) -> dict[int, dict]:
    return {int(it["path_id"]): it for it in json.load(open(FGR2R / f"FGR2R_{split}.json"))}


def parse(item: dict):
    """返回 [(子指令列表, 节点区间列表)]，每条原始指令一项；子指令为词列表。"""
    subs = item["new_instructions"]
    subs = ast.literal_eval(subs) if isinstance(subs, str) else subs
    views = item["chunk_view"]
    views = ast.literal_eval(views) if isinstance(views, str) else views
    return list(zip(subs, views))


def split_index(view, vi: int):
    return next((k for k, (s, e) in enumerate(view) if s <= vi and e >= vi + 1), None)


def prefix_ok(sub, view, vi: int):
    """返回切分点 k；不满足前缀条件时返回 None。"""
    k = split_index(view, vi)
    if k is None or k == 0:
        return None
    if TURN.search(" ".join(sub[k - 1])):
        return None
    return k


def suffix_ok(sub, view, vi: int):
    return split_index(view, vi)


# ---------------------------------------------------------------- 切分点映射回原文
def _norm(w: str) -> str:
    w = w.lower()
    return w[:4] if w.isalpha() else w


def boundary_char(original: str, subs, k: int):
    """第 k 条子指令在原始字符串中的起始字符位置；对齐失败返回 None。"""
    toks = [(m.group(0), m.start()) for m in WORD.finditer(original)]
    words = [t for t, _ in toks if any(c.isalnum() for c in t)]
    widx = [i for i, (t, _) in enumerate(toks) if any(c.isalnum() for c in t)]
    flat, cid = [], []
    for c, sub in enumerate(subs):
        for w in sub:
            if any(ch.isalnum() for ch in w):
                flat.append(w)
                cid.append(c)
    sm = difflib.SequenceMatcher(a=[_norm(w) for w in flat], b=[_norm(w) for w in words], autojunk=False)
    mapping = {}
    for blk in sm.get_matching_blocks():
        for t in range(blk.size):
            mapping[blk.a + t] = blk.b + t
    after = [mapping[i] for i in range(len(flat)) if cid[i] >= k and i in mapping]
    before = [mapping[i] for i in range(len(flat)) if cid[i] < k and i in mapping]
    if not after or not before:
        return None
    j = min(after)
    if before and max(before) >= j:
        return None
    return toks[widx[j]][1]


@dataclass
class Split:
    prefix: str
    suffix: str


def split_text(original: str, subs, k: int):
    c = boundary_char(original, subs, k)
    if c is None:
        return None
    pre, suf = original[:c].rstrip(), original[c:].strip()
    if not pre or not suf:
        return None
    return Split(pre, suf)


def join(prefix: str, suffix: str) -> str:
    """拼接前缀与后缀，修正衔接处的大小写与标点。

    - 前缀以句末标点结尾：后缀首字母大写（"…sofas. And stand…"）；
    - 前缀以词结尾、后缀以大写开头：补句号（"…room ahead. Go down…"）；
    - 其余情况直接以空格相接（"…waiting area, and turn right."）。
    """
    prefix, suffix = prefix.rstrip(), suffix.lstrip()
    if not prefix:
        return suffix
    if prefix[-1] in ".!?":
        suffix = suffix[:1].upper() + suffix[1:]
    elif prefix[-1].isalnum() and suffix[:1].isupper():
        prefix += "."
    return f"{prefix} {suffix}"
