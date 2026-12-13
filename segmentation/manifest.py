"""Validate the released v1.0 smart ABI without weights, WAVs or a device."""
from math import prod

from hybrid.package_config import ARCHIVES, HALF_PORTS, SMART_PCM, port_shapes
from hybrid.phoneme_breaks import legal_cut


def _ports(cap: int) -> tuple[int, int]:
    inputs, output = port_shapes(cap, pcm=cap in SMART_PCM)
    width = 2 if cap in HALF_PORTS else 4
    return width * sum(map(prod, inputs)), width * prod(output)


PORTS = {cap: _ports(cap) for cap in sorted(ARCHIVES)}


def _count(record: dict, key: str) -> int:
    value = record.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"{key}: expected a nonnegative integer")
    return value


def validate(row: dict, text: str, *, require_ports: bool = True) -> list[int]:
    parts = row.get("segments") if isinstance(row, dict) else None
    if not isinstance(text, str) or not isinstance(parts, list) or not parts:
        raise ValueError("Expected original phonemes and nonempty segments")
    # Each rejected duration probe produces at least two children.
    windows = (len(text) + 509) // 510
    if _count(row, "duration_only_runs") > len(parts) - windows:
        raise ValueError("Too many duration probes for this segment count")
    offset = samples = bytes_in = bytes_out = 0
    capacities = []
    for i, part in enumerate(parts):
        if not isinstance(part, dict):
            raise ValueError(f"Invalid segment {i}")
        begin, end = _count(part, "begin"), _count(part, "end")
        if not (offset == begin < end <= len(text)) or part.get("phonemes") != text[begin:end]:
            raise ValueError(f"Phoneme mismatch at segment {i}")
        if end - begin > 510 or not legal_cut(text, end):
            raise ValueError(f"Illegal phoneme boundary at segment {i}")
        if _count(part, "head_trim") or _count(part, "tail_trim"):
            raise ValueError(f"Trimmed segment {i}")
        frames = _count(part, "frames")
        if not 1 <= frames <= max(PORTS):
            raise ValueError(f"Invalid duration at segment {i}")
        cap = next(c for c in PORTS if frames <= c)
        capacities.append(cap)
        offset = end
        samples += frames * 600
        bytes_in += PORTS[cap][0]
        bytes_out += PORTS[cap][1]
    if offset != len(text):
        raise ValueError("Missing final phonemes")
    totals = {"samples": samples, "npu_runs": len(parts)}
    if require_ports or "input_bytes" in row or "output_bytes" in row:
        totals.update(input_bytes=bytes_in, output_bytes=bytes_out)
    for key, expected in totals.items():
        if _count(row, key) != expected:
            raise ValueError(f"{key}: expected {expected}, got {row[key]}")
    return capacities
