"""项目路径。所有脚本通过这里取路径，不写死在各处。"""

from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]            # stage_aware/
WORKSPACE = PROJ.parent                                # zhongqi_chunjing/
LIGHTNAV = WORKSPACE / "LightNav-0"

R2R_CE = LIGHTNAV / "data/datasets/R2R_VLNCE_v1-3_preprocessed"
FGR2R = LIGHTNAV / "data/datasets/FGR2R"
SCENES = LIGHTNAV / "data/scene_datasets"
CKPT = LIGHTNAV / "checkpoints/LightNav-0"
ACTION_TOKENIZER = CKPT / "action_tokenizer"

OUT = PROJ / "outputs"
PAIRS = OUT / "pairs"
