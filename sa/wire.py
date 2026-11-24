"""两个 conda 环境之间的进程通信：JSON 头 + 原始 numpy 字节（不用 pickle，避免两边 numpy 版本不一致）。"""

from __future__ import annotations

import json
from multiprocessing.connection import Client, Listener

import numpy as np

AUTH = b"stage_aware"


def send(conn, header: dict, arrays: dict | None = None) -> None:
    arrays = arrays or {}
    meta = {"h": header, "a": [[k, v.dtype.str, list(v.shape)] for k, v in arrays.items()]}
    conn.send_bytes(json.dumps(meta).encode())
    for v in arrays.values():
        conn.send_bytes(np.ascontiguousarray(v).tobytes())


def recv(conn) -> tuple[dict, dict]:
    meta = json.loads(conn.recv_bytes().decode())
    arrays = {}
    for k, dt, shape in meta["a"]:
        arrays[k] = np.frombuffer(conn.recv_bytes(), dtype=np.dtype(dt)).reshape(shape)
    return meta["h"], arrays


def listen(port: int) -> Listener:
    return Listener(("127.0.0.1", port), authkey=AUTH)


def connect(port: int):
    return Client(("127.0.0.1", port), authkey=AUTH)
