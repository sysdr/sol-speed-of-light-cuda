"""Hand-checked roofline examples. Each expected number is worked out in the comment above it."""

import pytest

from solbench.sol import (Device, arithmetic_intensity, attainable_flops, bound, elementwise_cost,
                          format_report, gemm_cost, load_devices, main, percent_of_sol,
                          ridge_point, score, sol_seconds)


def test_vector_add_intensity_is_one_twelfth():
    # c = a + b in fp32: read 4 + 4 bytes, write 4 bytes, do 1 add -> 1 FLOP / 12 bytes.
    nbytes, flops = elementwise_cost(1_000_000, "fp32")
    assert nbytes == 12_000_000
    assert flops == 1_000_000
    assert arithmetic_intensity(nbytes, flops) == pytest.approx(1 / 12)


def test_gemm_768_intensity_is_256():
    # FLOPs = 2 * 768^3 = 905,969,664. Bytes = 3 * 768^2 * 2 = 3,538,944. Ratio = 768 / 3 = 256.
    nbytes, flops = gemm_cost(768, 768, 768, "fp16")
    assert flops == 905_969_664
    assert nbytes == 3_538_944
    assert arithmetic_intensity(nbytes, flops) == 256


def test_ridge_points_match_hand_calculation():
    # RTX 3050 fp32: 6.77e12 / 168e9 = 40.30. H100 fp16: 989.4e12 / 3.35e12 = 295.3.
    assert ridge_point("rtx3050", "fp32") == pytest.approx(40.298, rel=1e-4)
    assert ridge_point("h100-sxm", "fp16") == pytest.approx(295.34, rel=1e-4)
    assert ridge_point("b200", "fp16") == pytest.approx(281.25)


def test_attainable_flops_is_min_of_two_roofs():
    # Below the ridge the slope wins: 10 FLOP/B * 168 GB/s = 1.68 TFLOP/s.
    assert attainable_flops(10, "rtx3050", "fp32") == pytest.approx(1.68e12)
    # Above the ridge the flat roof wins: the fp32 peak, 6.77 TFLOP/s.
    assert attainable_flops(1000, "rtx3050", "fp32") == pytest.approx(6.77e12)


def test_vector_add_is_memory_bound_on_every_gpu():
    nbytes, flops = elementwise_cost(1 << 26, "fp16")
    for key, device in load_devices().items():
        for dtype in device.peaks:
            assert bound(nbytes, flops, key, dtype) == "memory", (key, dtype)


def test_same_gemm_flips_bound_across_gpus():
    # Intensity 256 sits above the RTX 3050 (161) and RTX 5090 (234) ridges, below H100 (295) and B200 (281).
    nbytes, flops = gemm_cost(768, 768, 768, "fp16")
    assert bound(nbytes, flops, "rtx3050", "fp16") == "compute"
    assert bound(nbytes, flops, "rtx5090", "fp16") == "compute"
    assert bound(nbytes, flops, "h100-sxm", "fp16") == "memory"
    assert bound(nbytes, flops, "b200", "fp16") == "memory"


def test_sol_time_is_the_slower_of_memory_and_math():
    # 504 MB at 168 GB/s = 3 ms; 42 MFLOP at 6.77 TFLOP/s = 6.2 us. The memory time wins.
    assert sol_seconds(504e6, 42e6, "rtx3050", "fp32") == pytest.approx(3e-3)
    # 2 * 4096^3 = 137.44 GFLOP at 989.4 TFLOP/s = 138.91 us; its 100.7 MB need only 30 us.
    nbytes, flops = gemm_cost(4096, 4096, 4096, "fp16")
    assert sol_seconds(nbytes, flops, "h100-sxm", "fp16") == pytest.approx(138.911e-6, rel=1e-4)


def test_percent_of_sol_vector_add_rtx3050():
    # SOL time 3 ms, measured 4 ms -> 3 / 4 = 75%.
    nbytes, flops = elementwise_cost(42_000_000, "fp32")
    assert percent_of_sol(nbytes, flops, 4e-3, "rtx3050", "fp32") == pytest.approx(75.0)


def test_percent_of_sol_gemm_h100():
    # SOL time 138.91 us, measured 200 us -> 69.46%.
    nbytes, flops = gemm_cost(4096, 4096, 4096, "fp16")
    assert percent_of_sol(nbytes, flops, 200e-6, "h100-sxm", "fp16") == pytest.approx(69.456, rel=1e-4)


def test_score_above_100_percent_is_flagged():
    # 504 MB in 2 ms would need 252 GB/s on a 168 GB/s card: the accounting or the timer is wrong.
    lines = format_report(score(504e6, 42e6, "rtx3050", "fp32", seconds=2e-3))
    assert "score: 150.0% of speed of light" in lines
    assert any(line.startswith("warning: above 100% is impossible") for line in lines)


def test_missing_dtype_raises_and_lists_known_ones():
    with pytest.raises(ValueError, match="b200 has no fp32 peak.*fp16"):
        ridge_point("b200", "fp32")


def test_nonpositive_time_is_rejected():
    with pytest.raises(ValueError, match="seconds must be positive"):
        percent_of_sol(504e6, 42e6, 0.0, "rtx3050", "fp32")


def test_table_peaks_are_converted_to_si_units():
    devices = load_devices()
    assert set(devices) == {"rtx3050", "rtx5090", "h100-sxm", "b200"}
    h100 = devices["h100-sxm"]
    assert isinstance(h100, Device)
    assert h100.bandwidth == 3.35e12
    assert h100.peak("fp8") == pytest.approx(1978.9e12)


def test_cli_scores_a_raw_kernel(capsys):
    assert main(["--device", "rtx3050", "--dtype", "fp32",
                 "--bytes", "504e6", "--flops", "42e6", "--seconds", "4e-3"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "bound: memory" in out
    assert "SOL time: 3.000 ms" in out
    assert "score: 75.0% of speed of light" in out


def test_cli_gemm_without_seconds_prints_sol_time_only(capsys):
    assert main(["--device", "h100-sxm", "--dtype", "fp16", "--gemm", "4096,4096,4096"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "bound: compute" in out
    assert "SOL time: 138.911 us" in out
    assert not any(line.startswith("score:") for line in out)


def test_cli_reports_unknown_device(capsys):
    assert main(["--device", "rtx9999", "--elementwise", "1e6"]) == 2
    assert "unknown device 'rtx9999'" in capsys.readouterr().err
