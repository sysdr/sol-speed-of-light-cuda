# Guide: building `solbench/sol.py`

This is the first `solbench` lesson, so you start from an empty folder. At the end you will have a roofline model, a device table, a CLI and 16 tests that pass on any machine, no GPU required.

## Step 0: The layout

```text
code/
  requirements.txt
  pytest.ini
  main.py
  solbench/
    __init__.py
    sol.json
    sol.py
  tests/
    test_sol.py
```

The only dependency is pytest, pinned in `requirements.txt`:

```text
pytest==8.3.4
```

`pytest.ini` puts `code/` on the import path, so `tests/test_sol.py` can import `solbench` without an install step:

```text
[pytest]
pythonpath = .
testpaths = tests
```

Install it from `code/`:

```text
pip install -r requirements.txt
```

## Step 1: Write the device table

Create `solbench/sol.json`. Store human units (GB/s and TFLOP/s) so each number can be checked against a spec sheet at a glance, and add a `source` string that says where it came from. Here is the RTX 3050 entry:

```json
    "rtx3050": {
      "name": "NVIDIA GeForce RTX 3050 6GB",
      "arch": "sm_86",
      "memory_gbps": 168,
      "tflops": {"fp32": 6.77, "fp16": 27.1, "bf16": 27.1},
      "source": "Derived from the spec sheet: 2304 CUDA cores x 2 FLOP x 1.47 GHz boost; tensor fp16 is 4x fp32 on GA10x (FP16 accumulate); 96-bit GDDR6 at 14 Gbps."
    },
```

Add `rtx5090`, `h100-sxm` and `b200` the same way, with **dense** tensor peaks (half of any "with sparsity" number). Only list the dtypes you can cite. The B200 datasheet gives no fp32 number, so `b200` has no `fp32` entry.

The figures in this lesson's `sol.json` were checked in December 2026 against these NVIDIA documents:

| Key | Source | Bandwidth | Dense fp16 |
|---|---|---|---|
| `rtx3050` | GeForce RTX 3050 spec page (6 GB model) | 168 GB/s | 27.1 TFLOP/s |
| `rtx5090` | RTX Blackwell GPU architecture whitepaper | 1792 GB/s | 419 TFLOP/s |
| `h100-sxm` | H100 Tensor Core GPU datasheet, SXM column | 3350 GB/s | 989.4 TFLOP/s |
| `b200` | HGX B200 datasheet, per-GPU share | 8000 GB/s | 2250 TFLOP/s |

NVIDIA revises datasheets and ships new SKUs, so recheck these before you trust a score on newer hardware.

Watch for two model-specific details:

- **RTX 3050 memory.** The row is the 6 GB model (96-bit bus, 168 GB/s). The 8 GB model has a 128-bit bus and 224 GB/s (GeForce RTX 3050 spec page), so check which one you own.
- **GeForce accumulate rate.** The GA102 (Ampere) and RTX Blackwell whitepapers list GeForce fp16 tensor rates at half speed when accumulating in fp32. The table stores the fp16-accumulate rate, so read GeForce fp16 scores as optimistic.

## Step 2: Load it into SI units

In `solbench/sol.py`, a frozen `Device` holds bandwidth in bytes/s and peaks in FLOP/s. Converting once, at load time, means none of the math below has to think about units:

```python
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
```

`Device.peak` refuses to guess when a dtype isn't in the table:

```python
    def peak(self, dtype: str) -> float:
        if dtype not in self.peaks:
            known = ", ".join(sorted(self.peaks))
            raise ValueError(f"{self.key} has no {dtype} peak in sol.json (known: {known})")
        return self.peaks[dtype]
```

## Step 3: Count bytes and FLOPs from a shape

Counting by hand is where most roofline mistakes happen, so write it down once. `DTYPE_BYTES` gives the storage size per element (fp4 is half a byte):

```python
def elementwise_cost(n: int, dtype: str, inputs: int = 2, outputs: int = 1,
                     flops_per_element: int = 1) -> tuple[float, float]:
    """Bytes and FLOPs for out = f(in_1, ..., in_k) over n elements (default: c = a + b)."""
    return n * (inputs + outputs) * _dtype_bytes(dtype), n * flops_per_element


def gemm_cost(m: int, n: int, k: int, dtype: str) -> tuple[float, float]:
    """Compulsory bytes and FLOPs for C[m,n] = A[m,k] @ B[k,n].

    Each matrix crosses DRAM exactly once; one multiply-add counts as 2 FLOPs.
    """
    return (m * k + k * n + m * n) * _dtype_bytes(dtype), 2 * m * n * k
```

## Step 4: The roofline itself

Four small functions are the whole model:

```python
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
```

A kernel sitting exactly on the ridge counts as compute-bound. Either answer is defensible there; what matters is that the rule never changes.

## Step 5: SOL time and the score

```python
def sol_seconds(bytes_moved: float, flops: float, device: str | Device, dtype: str) -> float:
    d = get_device(device)
    return max(bytes_moved / d.bandwidth, flops / d.peak(dtype))


def percent_of_sol(bytes_moved: float, flops: float, seconds: float,
                   device: str | Device, dtype: str) -> float:
    if seconds <= 0:
        raise ValueError("seconds must be positive")
    return 100.0 * sol_seconds(bytes_moved, flops, device, dtype) / seconds
```

`score` bundles all of it into a `Report`, and `format_report` turns that into lines. The warning branch matters most:

```python
    if r.seconds is not None:
        lines.append(f"measured: {_fmt_seconds(r.seconds)}")
        lines.append(f"score: {r.percent:.1f}% of speed of light")
        if r.percent > 100:
            lines.append("warning: above 100% is impossible; recheck the byte/FLOP count or the timer")
```

## Step 6: The CLI

`build_parser` takes the work in one of three forms: `--gemm M,N,K`, `--elementwise N` or raw `--bytes`/`--flops`. `--seconds` is optional. Try each form from `code/`:

```text
python -m solbench.sol --list
python -m solbench.sol --device rtx3050 --dtype fp32 --bytes 504e6 --flops 42e6 --seconds 4e-3
python -m solbench.sol --device h100-sxm --dtype fp16 --gemm 4096,4096,4096
python -m solbench.sol --device b200 --dtype fp16 --elementwise 1e9
```

The second command should end with:

```text
bound: memory
SOL time: 3.000 ms
measured: 4.000 ms
score: 75.0% of speed of light
```

An unknown device or dtype prints `error: ...` to stderr and exits with code 2.

## Step 7: Tests on hand-checked examples

`tests/test_sol.py` puts the arithmetic for each expected value in a comment above it, so a reader can check the test without trusting the code. For example:

```python
def test_percent_of_sol_vector_add_rtx3050():
    # SOL time 3 ms, measured 4 ms -> 3 / 4 = 75%.
    nbytes, flops = elementwise_cost(42_000_000, "fp32")
    assert percent_of_sol(nbytes, flops, 4e-3, "rtx3050", "fp32") == pytest.approx(75.0)
```

Run them:

```text
python -m pytest -v
```

**Success:** 16 tests pass. In the verbose output, look for `test_same_gemm_flips_bound_across_gpus`: it shows one GEMM changing sides between consumer and datacenter cards.

## Step 8: Run the demo

```text
python main.py
```

`main.py` scores the 42M-element vector add on the RTX 3050 (75.0%), the 4096³ GEMM on the H100 (69.5%) and prints the 768³ GEMM table for all four GPUs. It needs no GPU and finishes in well under a second.
