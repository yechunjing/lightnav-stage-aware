#!/usr/bin/env bash
# 在 lightnav 推理环境中运行脚本：python 取自 lightnav conda 环境，PYTHONPATH 指向 LightNav-0/src，
# 并把环境自带的 NVIDIA 库放在系统库之前（与 LightNav-0/scripts/eval_habitat.sh 相同）。
#   ./run_lightnav.sh scripts/check_backends.py --backend hf
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
# 其他机器（如 V100 服务器）用环境变量 LIGHTNAV_ENV 指定 conda 环境路径
ENV=${LIGHTNAV_ENV:-/home/ubuntu/miniforge3/envs/lightnav}
NV=$(echo "$ENV"/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr ' ' ':')
export LD_LIBRARY_PATH="${NV}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$HERE/../LightNav-0/src:$HERE${PYTHONPATH:+:$PYTHONPATH}"
exec "$ENV/bin/python" "$@"
