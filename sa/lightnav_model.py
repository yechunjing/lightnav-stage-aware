"""LightNav-0 推理封装：构造与评测完全一致的输入、贪婪解码、teacher-forced 打分。

输入构造严格复用 LightNav-0 自身的代码路径，不另写一套：
  - 帧预处理：lightnav.inference.frame_preprocessing.rgb_frame_to_model_tensor
  - 样本：    lightnav.inference.samples.build_vln_traj_sample（SlowFast 分层 + 提示模板）
  - 张量化：  bundle.data_processor.process_sample
因此只要帧序列与指令相同，这里得到的输入与 Habitat 闭环评测时送入模型的输入相同。

一次决策步的输出为 5 个 token：<apos_*><opos_*><act_l0_*><act_l1_*><act_l2_*>。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
import torch

from sa.paths import CKPT

# 计算精度：环境变量 SA_DTYPE = bf16（默认，与 LightNav-0 训练 / 评测一致）| fp16（V100 上唯一能用张量核心的精度）| fp32。
# LightNav-0 以 bf16 加载模型；非 bf16 时在加载后整体转换，输入张量也按此精度传入。
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
DTYPE_NAME = os.environ.get("SA_DTYPE", "bf16")
DTYPE = DTYPES[DTYPE_NAME]

ACTION_RE = re.compile(r"<(apos|opos|act_l0|act_l1|act_l2)_(\d+)>")
SLOTS = ("apos", "opos", "act_l0", "act_l1", "act_l2")


def load_engine(backend: str = "hf", **overrides):
    from lightnav.inference.config import InferenceConfig
    from lightnav.inference.engine import build_engine

    cfg = InferenceConfig(model_path=str(CKPT), backend=backend, **overrides)
    engine, bundle = build_engine(cfg, task_type="vlnce")
    if backend == "hf" and DTYPE != torch.bfloat16:
        bundle.model.to(DTYPE)
        print(f"[stage_aware] model cast to {DTYPE_NAME}", flush=True)
    return engine, bundle


def parse_action(text: str) -> dict[str, int] | None:
    """'<apos_1136><opos_0><act_l0_136>...' → {'apos': 1136, ...}；格式不完整返回 None。"""
    found = dict((k, int(v)) for k, v in ACTION_RE.findall(text))
    return found if all(s in found for s in SLOTS) else None


def action_text(a: dict[str, int]) -> str:
    return "".join(f"<{s}_{a[s]}>" for s in SLOTS)


def frames_to_tensor(frames: list[np.ndarray], bundle) -> torch.Tensor:
    from lightnav.inference.frame_preprocessing import rgb_frame_to_model_tensor

    size = tuple(int(v) for v in bundle.video_size)
    return torch.stack([rgb_frame_to_model_tensor(f, size) for f in frames])


def build_sample(video: torch.Tensor, instruction: str, bundle, answer: str | None = None) -> dict:
    """video：截至当前决策步的全部历史帧（第 i 帧在下标 i），与 NavigationPolicy 的 SlowFast 缓冲一致。"""
    from lightnav.inference.samples import build_vln_traj_sample

    sample = build_vln_traj_sample(video, instruction, list(range(int(video.shape[0]))), bundle)
    if answer is not None:
        sample["conversations"][1]["value"] = answer
    return sample


# ---------------------------------------------------------------- 贪婪解码
def greedy(engine, video: torch.Tensor, instruction: str) -> str:
    engine.reset_episode_state()            # 关闭跨样本 ViT 缓存的影响
    sample = build_sample(video, instruction, engine.bundle)
    sample.pop("_allow_vit_cache", None)
    text, _ = engine.generate(sample)
    return text


# ---------------------------------------------------------------- teacher-forced 打分（仅 hf 后端）
@dataclass
class Scored:
    token_logprobs: list[float]          # 5 个动作 token 各自的 log p
    argmax_tokens: list[int]             # 各位置 teacher-forced 下的 argmax token id
    target_tokens: list[int]
    logprobs_full: torch.Tensor | None   # (5, V) float32，需要时返回（用于 KL）


def _forward_inputs(engine, sample: dict) -> tuple[dict, torch.Tensor]:
    bundle = engine.bundle
    inputs = bundle.data_processor.process_sample(sample, add_generation_prompt=False)
    labels = inputs["labels"]
    dev = bundle.device
    fwd = {}
    for k, v in inputs.items():
        if k in ("labels", "motion_sample_mask", "episode_index", "frame_index", "raw_action_text",
                 "dataset_name"):
            continue
        if k == "position_ids":
            # 数据处理器用 get_rope_index 算出的 3D M-RoPE 位置（训练时所用）：(3, L) → (3, 1, L)。
            # 注意：transformers 5.8 的 generate 在缺少 mm_token_type_ids 时会退化为 1D 文本位置，
            # 因此这里不依赖模型内部自动计算，而是显式传入。
            fwd[k] = v.to(bundle.device).unsqueeze(1) if v.dim() == 2 else v.to(bundle.device)
            continue
        if isinstance(v, torch.Tensor):
            v = v.to(dev, dtype=DTYPE) if v.dtype.is_floating_point else v.to(dev)
            if k in ("input_ids", "attention_mask", "image_mask", "video_mask"):
                v = v.unsqueeze(0)
            elif k == "pixel_values_videos" and v.dim() == 2:
                v = v.unsqueeze(0)
        fwd[k] = v
    # 与 _generate_hf 相同：post-ViT 池化参数通过属性传给模型，position_ids 交给模型自行计算
    original_grid = fwd.pop("_original_video_grid_thw", None)
    pool_factors = fwd.pop("_post_vit_pool_factors", None)
    fwd.pop("_post_vit_pool_spatial", None)
    target = getattr(bundle.model, "_post_vit_target", None)
    if target is not None and original_grid is not None:
        target._post_vit_original_grid = original_grid
        target._post_vit_pool_factors = pool_factors
    return fwd, labels


@torch.no_grad()
def score(engine, video: torch.Tensor, instruction: str, answer: str, keep_full: bool = False) -> Scored:
    """计算 answer（5 个动作 token）在 (instruction, video) 条件下的逐 token 对数概率。"""
    assert engine.backend == "hf", "teacher-forced 打分需要 hf 后端"
    sample = build_sample(video, instruction, engine.bundle, answer=answer)
    fwd, labels = _forward_inputs(engine, sample)
    out = engine.bundle.model(**fwd)
    logits = out.logits[0].float()                       # (L, V)
    ans = (labels != -100).nonzero(as_tuple=False).flatten().tolist()
    pos = ans[:5]                                         # 前 5 个答案 token = 动作 token（其后为 <|im_end|>）
    tgt = [int(labels[p]) for p in pos]
    lp = torch.log_softmax(logits[[p - 1 for p in pos]], dim=-1)   # 位置 p 的 token 由 p-1 处 logits 预测
    tok_lp = [float(lp[i, t]) for i, t in enumerate(tgt)]
    am = lp.argmax(-1).tolist()
    return Scored(tok_lp, am, tgt, lp.cpu() if keep_full else None)


@torch.no_grad()
def greedy_tf(engine, video: torch.Tensor, instruction: str) -> dict[str, int]:
    """基于显式 3D 位置的逐 token 贪婪解码（5 次前向）。

    因果模型中第 k 个位置的预测只依赖其前面的 token，所以每次把已解码部分接上占位 token，
    读取第 k 个位置的 argmax 即可。
    """
    tok = engine.bundle.tokenizer
    decoded: list[int] = []
    filler = {"apos": "<apos_0>", "opos": "<opos_0>", "act_l0": "<act_l0_0>",
              "act_l1": "<act_l1_0>", "act_l2": "<act_l2_0>"}
    for k, slot in enumerate(SLOTS):
        ans = tok.decode(decoded) + "".join(filler[s] for s in SLOTS[k:])
        sample = build_sample(video, instruction, engine.bundle, answer=ans)
        fwd, labels = _forward_inputs(engine, sample)
        logits = engine.bundle.model(**fwd).logits[0]
        pos = (labels != -100).nonzero(as_tuple=False).flatten().tolist()[k]
        decoded.append(int(logits[pos - 1].argmax()))
    return parse_action(tok.decode(decoded)) or {}


# ---------------------------------------------------------------- 带 KV 缓存的打分与解码（诊断用）
# 一个决策步的提示（视频历史 + 指令）很长，而候选答案只有 5 个 token。先对提示做一次前向并缓存 KV，
# 再在缓存上续写不同的候选答案或做贪婪解码，避免为每个候选重复编码整段视频。
# 位置编码沿用数据处理器给出的 3D M-RoPE 位置（答案 token 的位置与 token 内容无关）。
FILLER = "<apos_0><opos_0><act_l0_0><act_l1_0><act_l2_0>"
_SEQ_KEYS = ("input_ids", "attention_mask", "image_mask", "video_mask", "mm_token_type_ids")


@dataclass
class PromptState:
    cache: object                 # transformers DynamicCache，长度 = p0
    last_logits: torch.Tensor     # (V,) 提示最后一个位置的 logits（预测第 1 个答案 token）
    ans_pos: torch.Tensor         # (3, 1, 5) 答案 token 的 3D 位置
    p0: int                       # 第 1 个答案 token 在序列中的下标
    n_prompt: int


@torch.no_grad()
def encode_prompt(engine, video: torch.Tensor, instruction: str) -> PromptState:
    sample = build_sample(video, instruction, engine.bundle, answer=FILLER)
    fwd, labels = _forward_inputs(engine, sample)
    pos = (labels != -100).nonzero(as_tuple=False).flatten().tolist()[:5]
    p0 = pos[0]
    assert pos == list(range(p0, p0 + 5)), pos
    pf = {}
    for k, v in fwd.items():
        if k in _SEQ_KEYS and isinstance(v, torch.Tensor) and v.dim() >= 2 and v.shape[-1] == fwd["input_ids"].shape[-1]:
            v = v[..., :p0]
        elif k == "position_ids":
            v = v[..., :p0]
        pf[k] = v
    out = engine.bundle.model(**pf, use_cache=True)
    return PromptState(out.past_key_values, out.logits[0, -1].float(), fwd["position_ids"][..., p0:p0 + 5], p0, p0)


@torch.no_grad()
def _extend(engine, st: PromptState, tokens: list[int], start: int) -> torch.Tensor:
    """在缓存（当前长度 p0+start）上追加 tokens，返回各位置的 logits (n, V)。"""
    dev = engine.bundle.device
    n = len(tokens)
    out = engine.bundle.model(
        input_ids=torch.tensor([tokens], device=dev),
        attention_mask=torch.ones(1, st.p0 + start + n, dtype=torch.long, device=dev),
        position_ids=st.ans_pos[..., start:start + n],
        past_key_values=st.cache, use_cache=True)
    return out.logits[0].float()


@torch.no_grad()
def continue_logprobs(engine, st: PromptState, tokens: list[int], keep_full: bool = False):
    """答案 tokens（≤5 个）在提示条件下的逐 token log p；keep_full 时同时返回 (n, V) 的完整 log 分布。"""
    rows = [st.last_logits[None]]
    if len(tokens) > 1:
        rows.append(_extend(engine, st, tokens[:-1], 0))
        st.cache.crop(st.p0)
    lp = torch.log_softmax(torch.cat(rows), dim=-1)
    tok_lp = [float(lp[i, t]) for i, t in enumerate(tokens)]
    return tok_lp, (lp if keep_full else None)


@torch.no_grad()
def greedy_cached(engine, st: PromptState, allowed=None) -> list[int]:
    """在缓存上逐 token 贪婪解码 5 个动作 token。

    allowed：评测白名单。一个张量 = LightNav-0 默认的并集白名单（所有动作类 token 在每个位置都可选）；
    长度为 5 的列表 = 按位置约束（第 k 个位置只允许第 k 类 token，见 allowed_by_slot）。
    """
    logits = st.last_logits
    out = []
    for k in range(5):
        ids = allowed[k] if isinstance(allowed, (list, tuple)) else allowed
        if ids is not None:
            masked = torch.full_like(logits, float("-inf"))
            masked[ids] = logits[ids]
            logits = masked
        t = int(logits.argmax())
        out.append(t)
        if k < 4:
            logits = _extend(engine, st, [t], k)[-1]
    st.cache.crop(st.p0)
    return out


def allowed_ids(engine) -> torch.Tensor:
    return torch.tensor(engine._get_traj_allowed_token_ids(), device=engine.bundle.device)


def allowed_by_slot(engine) -> list[torch.Tensor]:
    """按位置约束的白名单：apos / opos / act_l0 / act_l1 / act_l2 各自的 token。

    若模型在并集白名单下的 argmax 本来就是该位置应有的类别，约束不改变输出；
    只有在模型把某类 token 放错位置（如 opos 之后直接输出 act_l2）时才起作用。"""
    tok = engine.bundle.tokenizer

    def probe(fmt):
        out = []
        for i in range(65536):
            t = tok.convert_tokens_to_ids(fmt(i))
            if t is None or t == tok.unk_token_id:
                break
            out.append(int(t))
        return torch.tensor(out, device=engine.bundle.device)
    return [probe(lambda i: f"<apos_{i}>"), probe(lambda i: f"<opos_{i}>"),
            probe(lambda i: f"<act_l0_{i}>"), probe(lambda i: f"<act_l1_{i}>"), probe(lambda i: f"<act_l2_{i}>")]


def decode_allowlist(engine, constrained: bool):
    return allowed_by_slot(engine) if constrained else allowed_ids(engine)


def action_token_ids(tok, a: dict[str, int]) -> list[int]:
    return [int(tok.convert_tokens_to_ids(f"<{s}_{a[s]}>")) for s in SLOTS]
