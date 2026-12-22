"""Roofline model and the % of speed-of-light score.

Speed of light (SOL) is the time a kernel would take if it ran at the card's
spec-sheet peak: either the memory system moves every byte at full bandwidth,
or the math units do every FLOP at full rate, whichever takes longer.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

TABLE_PATH = Path(__file__).with_name("sol.json")

# Bytes per element as stored in memory. tf32 lives in fp32 storage.
DTYPE_BYTES = {"fp64": 8, "fp32": 4, "tf32": 4, "fp16": 2, "bf16": 2, "fp8": 1, "fp4": 0.5}


@dataclass(frozen=True)
class Device:
    key: str
    name: str
    bandwidth: float  # bytes per second
    peaks: dict[str, float]  # FLOP per second, per dtype

    def peak(self, dtype: str) -> float:
        if dtype not in self.peaks:
            known = ", ".join(sorted(self.peaks))
            raise ValueError(f"{self.key} has no {dtype} peak in sol.json (known: {known})")
        return self.peaks[dtype]


def load_devices(path: Path = TABLE_PATH) -> dict[str, Device]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        key: Device(
            key=key,
            name=entry["name"],
            bandwidth=entry["memory_gbps"] * 1e9,
            peaks={dtype: tflops * 1e12 for dtype, tflops in entry["tflops"].items()},
        )
        for key, entry in raw["devices"].items()
    }


@lru_cache(maxsize=None)
def _default_devices() -> dict[str, Device]:
    return load_devices()


def get_device(device: str | Device) -> Device:
    if isinstance(device, Device):
        return device
    devices = _default_devices()
    if device not in devices:
        raise ValueError(f"unknown device {device!r} (known: {', '.join(devices)})")
    return devices[device]


def _dtype_bytes(dtype: str) -> float:
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"unknown dtype {dtype!r} (known: {', '.join(DTYPE_BYTES)})")
    return DTYPE_BYTES[dtype]


def elementwise_cost(n: int, dtype: str, inputs: int = 2, outputs: int = 1,
                     flops_per_element: int = 1) -> tuple[float, float]:
    """Bytes and FLOPs for out = f(in_1, ..., in_k) over n elements (default: c = a + b)."""
    return n * (inputs + outputs) * _dtype_bytes(dtype), n * flops_per_element


def gemm_cost(m: int, n: int, k: int, dtype: str) -> tuple[float, float]:
    """Compulsory bytes and FLOPs for C[m,n] = A[m,k] @ B[k,n].

    Each matrix crosses DRAM exactly once; one multiply-add counts as 2 FLOPs.
    """
    return (m * k + k * n + m * n) * _dtype_bytes(dtype), 2 * m * n * k


def arithmetic_intensity(bytes_moved: float, flops: float) -> float:
    if bytes_moved <= 0:
        raise ValueError("bytes_moved must be positive")
    return flops / bytes_moved


def ridge_point(device: str | Device, dtype: str) -> float:
    """Intensity (FLOP/byte) where the memory roof meets the compute roof."""
    d = get_device(device)
    return d.peak(dtype) / d.bandwidth


def attainable_flops(intensity: float, device: str | Device, dtype: str) -> float:
    """The roofline: the best FLOP/s any kernel of this intensity can reach."""
    d = get_device(device)
    return min(d.peak(dtype), intensity * d.bandwidth)


def bound(bytes_moved: float, flops: float, device: str | Device, dtype: str) -> str:
    if arithmetic_intensity(bytes_moved, flops) < ridge_point(device, dtype):
        return "memory"
    return "compute"


def sol_seconds(bytes_moved: float, flops: float, device: str | Device, dtype: str) -> float:
    d = get_device(device)
    return max(bytes_moved / d.bandwidth, flops / d.peak(dtype))


def percent_of_sol(bytes_moved: float, flops: float, seconds: float,
                   device: str | Device, dtype: str) -> float:
    if seconds <= 0:
        raise ValueError("seconds must be positive")
    return 100.0 * sol_seconds(bytes_moved, flops, device, dtype) / seconds


@dataclass(frozen=True)
class Report:
    device: Device
    dtype: str
    bytes_moved: float
    flops: float
    intensity: float
    ridge: float
    bound: str
    sol_seconds: float
    seconds: float | None
    percent: float | None


def score(bytes_moved: float, flops: float, device: str | Device, dtype: str,
          seconds: float | None = None) -> Report:
    d = get_device(device)
    return Report(
        device=d,
        dtype=dtype,
        bytes_moved=bytes_moved,
        flops=flops,
        intensity=arithmetic_intensity(bytes_moved, flops),
        ridge=ridge_point(d, dtype),
        bound=bound(bytes_moved, flops, d, dtype),
        sol_seconds=sol_seconds(bytes_moved, flops, d, dtype),
        seconds=seconds,
        percent=None if seconds is None else percent_of_sol(bytes_moved, flops, seconds, d, dtype),
    )


def _fmt_num(x: float) -> str:
    if x >= 100:
        return f"{x:.0f}"
    if x >= 1:
        return f"{x:.1f}"
    return f"{x:.3g}"


def _fmt_seconds(s: float) -> str:
    for unit, scale in (("s", 1.0), ("ms", 1e-3), ("us", 1e-6)):
        if s >= scale:
            return f"{s / scale:.3f} {unit}"
    return f"{s / 1e-9:.3f} ns"


def format_report(r: Report) -> list[str]:
    lines = [
        f"device: {r.device.name} ({r.dtype})",
        f"intensity: {_fmt_num(r.intensity)} FLOP/byte (ridge {_fmt_num(r.ridge)} FLOP/byte)",
        f"bound: {r.bound}",
        f"SOL time: {_fmt_seconds(r.sol_seconds)}",
    ]
    if r.seconds is not None:
        lines.append(f"measured: {_fmt_seconds(r.seconds)}")
        lines.append(f"score: {r.percent:.1f}% of speed of light")
        if r.percent > 100:
            lines.append("warning: above 100% is impossible; recheck the byte/FLOP count or the timer")
    return lines


def _count(text: str) -> int:
    return int(float(text))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m solbench.sol",
                                description="Score a kernel as % of speed of light.")
    p.add_argument("--list", action="store_true", help="print the device table and exit")
    p.add_argument("--device", default="rtx3050", help="key from sol.json")
    p.add_argument("--dtype", default="fp32")
    work = p.add_mutually_exclusive_group()
    work.add_argument("--gemm", metavar="M,N,K", help="C[M,N] = A[M,K] @ B[K,N]")
    work.add_argument("--elementwise", metavar="N", type=_count, help="c = a + b over N elements")
    work.add_argument("--bytes", type=float, help="bytes the kernel moves to and from DRAM")
    p.add_argument("--flops", type=float, default=0.0, help="FLOPs, used with --bytes")
    p.add_argument("--seconds", type=float, help="measured kernel time; omit to see SOL time only")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list:
        for key, d in _default_devices().items():
            peaks = ", ".join(f"{dt} {v / 1e12:g}" for dt, v in d.peaks.items())
            print(f"{key}: {d.name}, {d.bandwidth / 1e9:g} GB/s, TFLOP/s: {peaks}")
        return 0
    try:
        if args.gemm:
            m, n, k = (int(x) for x in args.gemm.split(","))
            bytes_moved, flops = gemm_cost(m, n, k, args.dtype)
        elif args.elementwise is not None:
            bytes_moved, flops = elementwise_cost(args.elementwise, args.dtype)
        elif args.bytes is not None:
            bytes_moved, flops = args.bytes, args.flops
        else:
            parser.error("give one of --gemm, --elementwise or --bytes")
        report = score(bytes_moved, flops, args.device, args.dtype, args.seconds)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print("\n".join(format_report(report)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
