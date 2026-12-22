# Summary: Day 1, Speed of Light

**Concept.** A kernel can't run faster than its speed of light (SOL): `max(bytes / bandwidth, FLOPs / peak FLOP/s)` with spec-sheet peaks. The larger term says whether it is memory-bound or compute-bound. The score is `100 × SOL time / measured time`. Above 100% means the byte/FLOP count or timer is wrong.

**Key insight.** "75% of SOL" doesn't depend on problem size or card, so it compares kernels that raw milliseconds can't.

**Built (code/).**
- `solbench/sol.json`: dense spec-sheet peaks for `rtx3050` (6 GB, 168 GB/s), `rtx5090`, `h100-sxm` and `b200`, in GB/s and TFLOP/s per dtype (fp64/fp32/tf32/fp16/bf16/fp8/fp4 where citable; B200 has no fp32).
- `solbench/sol.py`:
  - `Device`, `load_devices()` (converts to bytes/s and FLOP/s) and `get_device(key)`.
  - `DTYPE_BYTES`, `elementwise_cost(n, dtype)` and `gemm_cost(m, n, k, dtype)`, which return `(bytes, flops)` with compulsory GEMM traffic.
  - `arithmetic_intensity`, `ridge_point`, `attainable_flops`, `bound`, `sol_seconds` and `percent_of_sol(bytes, flops, seconds, device, dtype)`.
  - `score(...) -> Report` and `format_report(report)`, which prints lines like `score: 75.0% of speed of light`.
  - The CLI `python -m solbench.sol` takes `--device`, `--dtype`, `--gemm M,N,K` or `--elementwise N` or `--bytes`/`--flops`, plus an optional `--seconds`, or `--list`. It exits with code 2 on an unknown device or dtype.
- `tests/test_sol.py`: 16 hand-checked tests. `pytest.ini` sets `pythonpath = .`. `main.py` demos it.

**Reference numbers.** A 42M fp32 vector add on the RTX 3050 has a SOL time of 3 ms (75% at 4 ms). A 4096³ fp16 GEMM on the H100 has a SOL time of 138.911 µs (69.5% at 200 µs).

**Next.** Lesson 2 supplies verified, median-of-N measured times to feed `percent_of_sol`.
