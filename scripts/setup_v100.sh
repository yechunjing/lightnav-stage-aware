#!/usr/bin/env bash
# 在 V100 服务器上搭建与本机等价的实验环境。逐段执行（每段都可单独重跑），不要整段盲跑。
#
# 目录布局（sa/paths.py 按相对路径查找，必须保持）：
#   <ROOT>/LightNav-0/            官方代码 + data/ + checkpoints/
#   <ROOT>/stage_aware/           本仓库
#
# 需要的数据（共约 15.4 GB，不经过 git）：
#   LightNav-0/checkpoints/LightNav-0                    9.1 GB   Hugging Face 下载（见第 2 段）
#   LightNav-0/data/scene_datasets/mp3d/*/{*.glb,*.navmesh}  6.0 GB   只需这两类文件（MP3D 协议禁止公开再分发，只能机器间直接拷贝）
#   LightNav-0/data/datasets/R2R_VLNCE_v1-3_preprocessed   251 MB
#   LightNav-0/data/datasets/FGR2R                          15 MB
set -euo pipefail
ROOT=${ROOT:-$HOME/projects/lightnav}
step="${1:-help}"

case $step in
code)       # 1. 代码
  mkdir -p "$ROOT" && cd "$ROOT"
  [ -d LightNav-0 ] || git clone https://github.com/lightorigins/LightNav-0.git
  # 代码在私有仓库 haonan-ai/zhongqi 的 stage_aware 分支；V100 账号需有该仓库的读权限（如在仓库添加只读 Deploy key）
  [ -d stage_aware ] || git clone -b stage_aware "${STAGE_AWARE_REMOTE:-git@github.com:haonan-ai/zhongqi.git}" stage_aware
  ;;
ckpt)       # 2. 模型权重：V100 访问不了 Hugging Face，从 ModelScope 下载（同一文件，SHA-256 已核对一致）
  "$HOME/anaconda3/envs/lightnav/bin/python" -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple modelscope
  "$HOME/anaconda3/envs/lightnav/bin/modelscope" download --model LightOriginsHQ/LightNav-0 --local_dir "$ROOT/LightNav-0/checkpoints/LightNav-0"
  sha256sum "$ROOT/LightNav-0/checkpoints/LightNav-0/model-00001-of-00001.safetensors"   # 应为 ffc4a925378a881a...
  ;;
data)       # 3. 数据：从本机直接拷贝（在 V100 上执行；SRC=user@本机地址）
  : "${SRC:?设置 SRC=user@host（本机）}"
  R=/home/ubuntu/z_move/zhongqi/zhongqi_chunjing/LightNav-0/data
  mkdir -p "$ROOT/LightNav-0/data/datasets" "$ROOT/LightNav-0/data/scene_datasets/mp3d"
  rsync -a --info=progress2 "$SRC:$R/datasets/R2R_VLNCE_v1-3_preprocessed" "$SRC:$R/datasets/FGR2R" "$ROOT/LightNav-0/data/datasets/"
  rsync -a --info=progress2 --include='*/' --include='*.glb' --include='*.navmesh' --exclude='*' \
    "$SRC:$R/scene_datasets/mp3d/" "$ROOT/LightNav-0/data/scene_datasets/mp3d/"
  # 已有的诊断 / 闭环结果（约 40 MB；check_dtype 与三方对比要用基座的 bf16 结果作参照）
  S=/home/ubuntu/z_move/zhongqi/zhongqi_chunjing/stage_aware/outputs
  mkdir -p "$ROOT/stage_aware/outputs"
  rsync -a "$SRC:$S/diag" "$SRC:$S/closed_loop" "$ROOT/stage_aware/outputs/"
  ;;
env_lightnav)   # 4. 推理 / 训练环境（Python 3.11；与本机相同的 torch 2.10.0 / transformers 5.8.0，
                #    PyPI 的 torch 2.10.0 已包含 V100 的 sm_70；V100 不需要 vLLM，不装）
  # 驱动 550（CUDA 12.4）：用 torch 的 cu126 版本；该索引把 nvidia-* 依赖指向 V100 访问不了的 pypi.nvidia.com，
  # 所以先不带依赖装本体，再从清华镜像补齐依赖。git 也从 conda-forge 装进这个环境（无需 sudo）。
  conda create -y -n lightnav --override-channels -c conda-forge python=3.11 git
  PY=$(conda info --base)/envs/lightnav/bin/python
  $PY -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu126 "torch==2.10.0+cu126" "torchvision==0.25.0+cu126"
  $PY -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "torch==2.10.0" "torchvision==0.25.0"
  $PY -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e "$ROOT/LightNav-0[video]" matplotlib
  echo "之后运行 stage_aware 脚本前： source $ROOT/v100.env"
  ;;
env_habitat)    # 5. Habitat 环境（与 LightNav-0 官方步骤相同）
  cd "$ROOT/LightNav-0"
  sed '/^  - defaults$/d' habitat_server/environment.yml > /tmp/lightnav_habitat_env.yml   # defaults 频道需确认条款
  conda env create -n lightnav_habitat -f /tmp/lightnav_habitat_env.yml
  HP=$(conda info --base)/envs/lightnav_habitat/bin/python
  $HP -m pip install --no-deps "habitat-lab==0.3.20231024"
  $HP -m pip install --force-reinstall "numpy>=1.20,<1.24"
  $HP -m pip install -e habitat_server "matplotlib<3.9"
  ;;
egl)        # 5b. 系统驱动若没有 NVIDIA EGL（/usr/share/glvnd/egl_vendor.d 只有 50_mesa.json），habitat-sim 无法离屏渲染。
            #     不用 sudo：下载与驱动同版本的 libnvidia-gl 包解压到用户目录，用环境变量指向它（V100 上驱动为 550.54.15）
  V=$(sed -n 's/.*Kernel Module *\([0-9.]*\).*/\1/p' /proc/driver/nvidia/version)
  D=$ROOT/nvidia_egl; mkdir -p $D/lib && cd $D
  python3 -c "import urllib.request; urllib.request.urlretrieve('https://mirrors.tuna.tsinghua.edu.cn/ubuntu/pool/restricted/n/nvidia-graphics-drivers-550-server/libnvidia-gl-550-server_${V}-0ubuntu2_amd64.deb', 'gl.deb')"
  dpkg-deb -x gl.deb extract && cp -a extract/usr/lib/x86_64-linux-gnu/*.so* lib/
  echo "export __EGL_VENDOR_LIBRARY_FILENAMES=$D/extract/usr/share/glvnd/egl_vendor.d/10_nvidia.json" >> $ROOT/v100.env
  echo "export LD_LIBRARY_PATH=$D/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}" >> $ROOT/v100.env
  ;;
regen)      # 6. 重新生成配对与分岔样本（确定性，结果应与本机一致；约 1 小时）
  cd "$ROOT/stage_aware"
  for s in val_unseen train; do
    python3 scripts/build_pairs.py --split $s
    "$HABITAT_PY" scripts/gen_forks.py --split $s
  done
  "$HABITAT_PY" scripts/gen_neutral.py --split val_unseen
  "$HABITAT_PY" scripts/gen_neutral.py --split train --all-steps
  ;;
check)      # 7. 可行性检查：渲染等价、fp16 数值、速度（单卡即可）
  cd "$ROOT/stage_aware"
  "$HABITAT_PY" scripts/check_render.py || true   # 需要 episode 664 的评测录像；没有就跳过
  SA_DTYPE=fp16 CUDA_VISIBLE_DEVICES=0 ./run_lightnav.sh scripts/check_dtype.py --n 100
  ;;
*)
  sed -n 2,13p "$0"; echo "用法: ROOT=... bash scripts/setup_v100.sh {code|ckpt|data|env_lightnav|env_habitat|egl|regen|check}"
  ;;
esac
