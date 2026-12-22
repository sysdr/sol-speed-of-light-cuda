# Day 1: Speed of Light: Scoring a Kernel Against Its Fastest Possible Time

Your kernel runs in 4 ms. Is that good?

On its own the number tells you nothing. On a card with 168 GB/s of memory bandwidth, 4 ms is good for a kernel that has to stream 504 MB (the floor is 3 ms), and poor for one that streams 50 MB (the floor is 0.3 ms). What you need is a second number: the fastest this kernel could **ever** run on this card. Kernel teams call that time the **speed of light** (SOL), and they report every kernel as a percentage of it. Today you build the part of `solbench` that computes that one score.

By the end you will have `solbench/sol.py` and a command that prints a line like this:

```text
score: 75.0% of speed of light
```

No GPU needed today. Everything here is arithmetic, and that's on purpose: you can score a kernel before you write it.

## The floor: SOL time

A GPU kernel does two kinds of work:

- **It moves bytes** between DRAM (the card's main memory) and the chip. The spec sheet tells you how many bytes per second that can be: the **memory bandwidth**.
- **It does math**, measured in FLOPs (floating-point operations: one add or one multiply). The spec sheet gives a **peak FLOP/s** for each data type.

Both run at the same time, overlapped. So the kernel can't finish faster than the slower of the two jobs:

```text
SOL time = max( bytes / bandwidth , FLOPs / peak FLOP/s )
```

That one line is the whole model. The rest of the lesson only feeds it numbers and reads its answer.

The term that wins also tells you what to fix. If the bytes term is larger, the kernel is **memory-bound** and only fewer bytes will make it faster; if the math term is larger, it is **compute-bound**. For a GEMM, count the **compulsory** bytes (each matrix crosses DRAM once); a real kernel moves more, and the score exposes that gap.

## The score: % of speed of light

Once you have the SOL time, scoring is one division:

```text
% of SOL = 100 × SOL time / measured time
```

{{diagram:score-pipeline}}

Worked example on the RTX 3050: a vector add over 42 million fp32 elements moves 504 MB. At 168 GB/s that takes exactly 3 ms; the 42 MFLOP would take 6 µs. So SOL is 3 ms. Measure 4 ms and the score is 75%.

"4 ms" depends on the problem size and the card. "75% of SOL" doesn't, so you can compare a copy kernel on an RTX 3050 with a GEMM on an H100. Nsight Compute's *GPU Speed Of Light* section uses the same idea (you will read it in lesson 4).

The peaks are spec-sheet numbers, so no real kernel reaches 100%. A score above 100% means you under-counted bytes or stopped the timer early.

## How the code shows it

The score is two functions in `solbench/sol.py`:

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

Around them, `elementwise_cost` and `gemm_cost` turn a problem shape into `(bytes, flops)`, and `bound` reports which side of the max wins. The CLI wraps it all:

```text
$ python -m solbench.sol --device h100-sxm --dtype fp16 --gemm 4096,4096,4096 --seconds 200e-6
device: NVIDIA H100 SXM5 80GB (fp16)
intensity: 1365 FLOP/byte (ridge 295 FLOP/byte)
bound: compute
SOL time: 138.911 us
measured: 200.000 us
score: 69.5% of speed of light
```

Leave out `--seconds` and you get the SOL time on its own: the target to beat before you write a kernel.

## How you know it worked

Run the tests from `code/`:

```text
python -m pytest -v
```

All 16 pass. The numeric tests check answers you can redo on paper, with the arithmetic in their comments; the rest check the error handling and the CLI output. Then run `python main.py`: it prints the two worked examples above, ending each with its `score:` line.

## Your takeaway

Before you time your next kernel, write down three numbers: bytes moved, FLOPs done, target GPU. Run `python -m solbench.sol` with those numbers and no `--seconds`. You'll know the best time you could get, before you write any CUDA. Tomorrow `solbench` starts producing the measured time too, and proving the output is correct before it trusts the clock.
