"""闭环测试的模型端（lightnav 环境）：接收逐步画面，返回动作 token、航点与 Habitat 速度指令。

  ./run_lightnav.sh scripts/policy_server.py --port 6111

与 LightNav-0 评测一致的部分：SlowFast 全历史（第 i 帧在下标 i）、动作 token 白名单贪婪解码、
TrackingAgent.decode_waypoints（含停止码处理）、select_action_waypoint + first_waypoint_to_velocity_cmd。
解码走本仓库的 KV 缓存 HF 前向（显式 3D 位置），与开环诊断同一套模型调用，便于基座与训练后模型对比。
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sa import lightnav_model as M     # noqa: E402
from sa import wire                    # noqa: E402
from sa.paths import ACTION_TOKENIZER  # noqa: E402

DT, LIN, ANG = 0.1, (0.0, 2.5), (-300.0, 300.0)     # habitat_server/configs/vlnce_r2r.yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=6111)
    ap.add_argument("--lora", default="", help="训练得到的 LoRA 权重（outputs/train/<tag>/lora_*.pt）")
    ap.add_argument("--constrained", action="store_true", help="按位置约束解码（每个位置只允许对应类别的 token）")
    a = ap.parse_args()

    from lightnav.habitat.policy import select_action_waypoint
    from lightnav.tracking import TrackingAgent
    from lightnav.traj_vocab import load_rvq_bundle
    from lightnav.velocity import first_waypoint_to_velocity_cmd

    engine, bundle = M.load_engine("hf")
    if a.lora:
        from sa import lora as L
        L.load_lora(bundle.model, Path(a.lora))
        bundle.model.eval()
        print(f"loaded LoRA {a.lora}", flush=True)
    tok = bundle.tokenizer
    allowed = M.decode_allowlist(engine, a.constrained)
    decoder = TrackingAgent(engine, num_history_frames=int(bundle.num_history_frames),
                            rvq_bundle=load_rvq_bundle(ACTION_TOKENIZER, 10, num_frames=0, load_cluster_ids=False))

    listener = wire.listen(a.port)
    print(f"[policy_server] ready on {a.port}", flush=True)
    while True:
        conn = listener.accept()
        frames: list[torch.Tensor] = []
        instruction = ""
        try:
            while True:
                h, arr = wire.recv(conn)
                if h["cmd"] == "start":
                    instruction = h["instruction"]
                    frames = []
                    if h.get("frames") and h["t0"] > 0:
                        rgb = np.load(h["frames"])["rgb"][: h["t0"]]
                        frames = list(M.frames_to_tensor(list(rgb), bundle))
                    wire.send(conn, {"ok": True, "n_frames": len(frames)})
                elif h["cmd"] == "step":
                    t0 = time.time()
                    frames.append(M.frames_to_tensor([arr["rgb"]], bundle)[0])
                    st = M.encode_prompt(engine, torch.stack(frames), instruction)
                    text = tok.decode(M.greedy_cached(engine, st, allowed))
                    del st
                    try:
                        wp, _ = decoder.decode_waypoints(text)
                        _, w = select_action_waypoint(np.asarray(wp, dtype=np.float32))
                    except ValueError:
                        wp, w = np.zeros((10, 3), np.float32), np.zeros(3, np.float32)
                    cmd = first_waypoint_to_velocity_cmd(w, DT, LIN, ANG)["action_args"]
                    wire.send(conn, {"text": text, "cmd": cmd, "latency": time.time() - t0},
                              {"waypoints": np.asarray(wp, dtype=np.float32)})
                elif h["cmd"] == "close":
                    wire.send(conn, {"ok": True})
                    break
        except EOFError:
            pass
        conn.close()


if __name__ == "__main__":
    main()
