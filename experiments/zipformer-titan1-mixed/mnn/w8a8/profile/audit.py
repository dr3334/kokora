"""Join recorded user-mode sample PCs to exact Arm INT8 instructions."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import NamedTuple


INT8 = frozenset({"sdot", "udot", "usdot", "sudot", "smmla", "ummla", "usmmla"})
DISASSEMBLY = re.compile(r"^\s*([0-9a-f]+):\s+([0-9a-f]{8})\s+([a-z][a-z0-9.]*)\s*(.*)$")
CSV_FIELDS = (
    "profile", "event", "pid", "tid", "thread", "cpu", "time_ns", "period",
    "dso", "ip", "map_start", "map_end", "map_pgoff", "file_offset",
    "vaddr", "report_vaddr", "instruction_word", "mnemonic", "operands",
)


class ExecSegment(NamedTuple):
    offset: int
    vaddr: int
    size: int


class Instruction(NamedTuple):
    word: str
    mnemonic: str
    operands: str

    @property
    def int8(self):
        return self.mnemonic in INT8


def decode_instructions(lines):
    result = {}
    for line in lines:
        m = DISASSEMBLY.match(line)
        if m is not None:
            addr, word, opcode, args = m.groups()
            result[int(addr, 16)] = Instruction(word, opcode, args.rstrip())
    return result


def resolve_ip(ip, start, end, pgoff, segments, report_vaddr):
    if not start <= ip < end or ip % 4:
        return None
    file_offset = ip - start + pgoff
    match = [seg.vaddr + file_offset - seg.offset for seg in segments
             if seg.offset <= file_offset and file_offset + 4 <= seg.offset + seg.size]
    if len(match) != 1 or match[0] != report_vaddr:
        return None
    return match[0]


def toolchain(ndk):
    host = "windows-x86_64" if sys.platform == "win32" else "linux-x86_64"
    return ndk / "toolchains/llvm/prebuilt" / host / "bin"


def native_path(bindir, name):
    return str(bindir / (name + (".exe" if sys.platform == "win32" else "")))


def read_elf(ndk, elf):
    bin_dir = toolchain(ndk)
    header = subprocess.check_output(
        [native_path(bin_dir, "llvm-readelf"), "-h", "-W", "-l", "-n", str(elf)], text=True
    )
    if not re.search(r"Machine:\s+AArch64", header):
        raise ValueError(f"Not an AArch64 ELF: {elf}")
    build = re.search(r"Build ID:\s*([0-9a-f]+)", header, re.IGNORECASE)
    if build is None:
        raise ValueError(f"GNU Build ID missing from {elf}")
    segments = []
    for row in header.splitlines():
        parts = row.split()
        if parts and parts[0] == "LOAD" and "E" in parts[6:-1]:
            segments.append(ExecSegment(int(parts[1], 16), int(parts[2], 16), int(parts[4], 16)))
    if not segments:
        raise ValueError(f"No executable PT_LOAD in {elf}")
    with subprocess.Popen(
        [native_path(bin_dir, "llvm-objdump"), "-d", "--mattr=+dotprod,+i8mm", str(elf)],
        stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
    ) as disasm:
        instructions = decode_instructions(disasm.stdout)
        if disasm.wait() or not instructions:
            raise RuntimeError(f"AArch64 disassembly failed: {elf}")
    return build.group(1).lower(), segments, instructions


def count_profile(report, path, library, expected_event, writer, build_id, segments, instructions):
    counts = Counter()
    events = Counter()
    mnemonics = Counter()
    dsos = Counter()
    address_hist = Counter()
    record_ids = {}
    addr_examples = {}
    report.SetRecordFile(str(path))
    cmd = report.GetRecordCmd()
    arch = report.GetArch()
    if arch not in ("arm64", "aarch64"):
        raise ValueError(f"{path}: not an Arm64 recording (arch={arch!r})")
    while (sample := report.GetNextSample()) is not None:
        counts["all_samples"] += 1
        event = report.GetEventOfCurrentSample().name
        events[event] += 1
        if sample.in_kernel:
            counts["kernel_samples"] += 1
            continue
        if event.partition(":")[0] != expected_event:
            counts["other_event_user_samples"] += 1
            continue
        counts["user_event_samples"] += 1
        sym = report.GetSymbolOfCurrentSample()
        dso = sym.dso_name
        dsos[dso] += 1
        if dso.rsplit("/", 1)[-1] != library.name:
            continue
        counts["library_samples"] += 1
        if dso not in record_ids:
            record_ids[dso] = report.GetBuildIdForPath(dso).lower().removeprefix("0x")
        if record_ids[dso] != build_id:
            counts["build_id_rejected_samples"] += 1
            continue
        if not sym.mapping:
            counts["mmap_elf_rejected_samples"] += 1
            continue
        m = sym.mapping.contents
        vaddr = resolve_ip(sample.ip, m.start, m.end, m.pgoff, segments, sym.vaddr_in_file)
        if vaddr is None:
            counts["mmap_elf_rejected_samples"] += 1
            continue
        insn = instructions.get(vaddr)
        if insn is None:
            counts["no_decoded_instruction_samples"] += 1
            continue
        counts["library_decoded_samples"] += 1
        if not insn.int8:
            continue
        counts["int8_samples"] += 1
        address_hist[vaddr] += 1
        mnemonics[insn.mnemonic] += 1
        addr_examples.setdefault(vaddr, hex(sample.ip))
        writer.writerow(dict(zip(CSV_FIELDS, (
            path.name, event, sample.pid, sample.tid, sample.thread_comm,
            sample.cpu, sample.time, sample.period, dso, hex(sample.ip), hex(m.start), hex(m.end),
            hex(m.pgoff), hex(sample.ip - m.start + m.pgoff), hex(vaddr), hex(sym.vaddr_in_file),
            insn.word, insn.mnemonic, insn.operands,
        ))))
    return {
        "profile": path.name, "record_cmd": cmd, "arch": arch, "events": dict(events),
        "all_samples": counts["all_samples"], "user_event_samples": counts["user_event_samples"],
        "kernel_samples": counts["kernel_samples"], "other_event_user_samples": counts["other_event_user_samples"],
        "library_samples": counts["library_samples"], "build_ids_from_profile": record_ids,
        "build_id_rejected_samples": counts["build_id_rejected_samples"],
        "mmap_elf_rejected_samples": counts["mmap_elf_rejected_samples"],
        "no_decoded_instruction_samples": counts["no_decoded_instruction_samples"],
        "library_decoded_samples": counts["library_decoded_samples"],
        "int8_samples": counts["int8_samples"], "int8_by_mnemonic": dict(mnemonics),
        "unique_int8_vaddrs": len(address_hist),
        "int8_by_vaddr": [
            {"vaddr": hex(vaddr), "samples": count, "ip_example": addr_examples[vaddr],
             **instructions[vaddr]._asdict()}
            for vaddr, count in address_hist.most_common()
        ],
        "top_sampled_dsos": dict(dsos.most_common(12)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_ndk = Path(os.getenv("LOCALAPPDATA", "")) / "Android/Sdk/ndk/28.1.13356709"
    parser.add_argument("--ndk", type=Path, default=Path(os.getenv("ANDROID_NDK_HOME", default_ndk)))
    parser.add_argument("--lib", type=Path, required=True, help="The exact ARM64 libMNN.so used in capture")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--event", default="task-clock", help="Event to match, ignoring privilege modifiers")
    parser.add_argument("profiles", nargs="+", type=Path)
    args = parser.parse_args()
    for p in [args.lib, *args.profiles]:
        if not p.is_file():
            parser.error(f"missing file: {p}")
    sys.path.insert(0, str(args.ndk / "simpleperf"))
    from simpleperf_report_lib import ReportLib

    build_id, segments, instructions = read_elf(args.ndk, args.lib)
    args.out.mkdir(parents=True, exist_ok=True)
    profiles = []
    with (args.out / "hits.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for path in args.profiles:
            reader = ReportLib()
            try:
                stats = count_profile(reader, path, args.lib, args.event, writer,
                                      build_id, segments, instructions)
            finally:
                reader.Close()
            profiles.append(stats)
            print(f"{path.name}: {stats['int8_samples']} exact INT8-PC hits; "
                  f"{stats['library_decoded_samples']} decoded / {stats['library_samples']} library samples; "
                  f"{stats['user_event_samples']} user {args.event} samples")
    result = {"elf": str(args.lib), "elf_build_id": build_id, "profiles": profiles}
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
