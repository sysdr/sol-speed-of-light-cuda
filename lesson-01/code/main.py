"""Day 1 demo: score two kernels and watch one GEMM change sides across four GPUs."""

from solbench.sol import (_default_devices, bound, elementwise_cost, format_report,
                          gemm_cost, ridge_point, score)


def section(title: str, lines: list[str]) -> None:
    print(f"== {title} ==")
    print("\n".join(lines))
    print()


def main() -> None:
    # 42M fp32 elements: 3 x 4 bytes x 42e6 = 504 MB, 168 GB/s moves it in exactly 3 ms.
    nbytes, flops = elementwise_cost(42_000_000, "fp32")
    section("vector add, 42M fp32, measured 4 ms on RTX 3050",
            format_report(score(nbytes, flops, "rtx3050", "fp32", seconds=4e-3)))

    nbytes, flops = gemm_cost(4096, 4096, 4096, "fp16")
    section("4096^3 fp16 GEMM, measured 200 us on H100 SXM",
            format_report(score(nbytes, flops, "h100-sxm", "fp16", seconds=200e-6)))

    nbytes, flops = gemm_cost(768, 768, 768, "fp16")
    rows = [f"{key}: ridge {ridge_point(key, 'fp16'):.0f} FLOP/byte -> "
            f"{bound(nbytes, flops, key, 'fp16')}-bound"
            for key in _default_devices()]
    section("768^3 fp16 GEMM (intensity 256 FLOP/byte) on four GPUs", rows)


if __name__ == "__main__":
    main()
