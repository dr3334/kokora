# Runtime archive ABI per measured duration bucket (40 acoustic frames/s).
ARCHIVES={32:"bucket32-fold",65:"bucket-fold",128:"bucket128-fold",200:"bucket200-fold-fp16io"}
# Less boundary traffic at essentially the same whole-model latency on MT6897.
SMART_PCM={65:"waveopt/release65/wave.dla"}
HALF_PORTS = frozenset({200})


def port_shapes(capacity: int, *, pcm: bool) -> tuple[list[list[int]], list[int]]:
    big = 120 * capacity + 1
    inputs = [[1, 512, 2 * capacity], [1, 22, big], [1, 128], [1, 140 * capacity + 3]]
    output = [1, 1, big - 1, 5] if pcm else [1, 22, big]
    return inputs, output
