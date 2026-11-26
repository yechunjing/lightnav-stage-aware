"""多卡并行：把有序任务列表切成 n 个连续区块（同一场景 / 同一组帧尽量落在同一分片，减少重复加载）。

各脚本的 --shard i/n 参数：取第 i 块（0 起），输出文件名加后缀 .shard{i}of{n}，跑完后按顺序拼接即可。
每个分片用 CUDA_VISIBLE_DEVICES 指定一张卡。
"""


def parse(spec: str) -> tuple[int, int]:
    if not spec:
        return 0, 1
    i, n = (int(x) for x in spec.split("/"))
    assert 0 <= i < n, spec
    return i, n


def take(seq: list, spec: str) -> list:
    i, n = parse(spec)
    return seq[i * len(seq) // n:(i + 1) * len(seq) // n]


def suffix(spec: str) -> str:
    i, n = parse(spec)
    return "" if n == 1 else f".shard{i}of{n}"
