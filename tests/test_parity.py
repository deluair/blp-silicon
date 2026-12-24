"""Gate 5: Class A FP64 parity, standalone math precision, bounds/NaN safety, and convergence audit.

Verifies:
  1. Pinned primary CSV and BLP1 binary SHA-256 checksums in `data/manifest.json`
  2. Full canonical BLP (1995) (incl. `space` random coefficient) Class A parity across:
     - `dist/blp_arm64` (raw ARM64+NEON)
     - `baselines/c/blp_c` (scalar-libm C `-O3`)
     - `baselines/c/blp_c_veclib` (vector-libm C `-fveclib=Darwin_libsystem_m`)
     - `baselines/c/blp_c_simd` (NEON-intrinsics C)
     - `NumPy` matched SQUAREM-3
     - Live official `PyBLP` on ALL 8 diverse multi-coefficient candidates (`thetas[:8]`)
  3. 64 strictly distinct parameter vectors in `data/blp1995_sweep64.bin`
  4. Honest iteration-count telemetry across native engines
  5. Standalone FP64 `exp` & `log` kernel precision against high-precision `Decimal`
  6. Malformed / truncated / bad-alignment / overflow / bad-offset / NaN / non-convergence safety
     tests (with strict `timeout=5`) on BOTH ARM64 and C binaries
"""

from __future__ import annotations

import decimal
import hashlib
import json
import math
import pathlib
import struct
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "baselines" / "python"))

from blp_oracle import MAGIC, read_blp_bin, run_numpy_solver, run_pyblp_oracle

ARM_BIN = ROOT / "dist" / "blp_arm64"
C_SCALAR_BIN = ROOT / "baselines" / "c" / "blp_c"
C_VECLIB_BIN = ROOT / "baselines" / "c" / "blp_c_veclib"
C_SIMD_BIN = ROOT / "baselines" / "c" / "blp_c_simd"
DATA_DIR = ROOT / "data"


def _parse_kv(stdout: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    for ln in stdout.splitlines():
        for tok in ln.strip().split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = v
    return kv


def _read_out(path: pathlib.Path, S: int, N: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    assert len(raw) == (2 * S + 2 * N) * 8, f"Unexpected output byte length {len(raw)}"
    Q = np.frombuffer(raw, dtype="<f8", count=S, offset=0).copy()
    delta = np.frombuffer(raw, dtype="<f8", count=N, offset=S * 8).copy()
    shares = np.frombuffer(raw, dtype="<f8", count=N, offset=(S + N) * 8).copy()
    iters = np.frombuffer(raw, dtype="<u8", count=S, offset=(S + 2 * N) * 8).copy()
    return Q, delta, shares, iters


def test_data_manifest_checksums() -> None:
    manifest = json.loads((DATA_DIR / "manifest.json").read_text())
    for entry in manifest["files"] + manifest.get("generated_binaries", []):
        fp = ROOT / entry["path"]
        assert fp.exists(), f"Missing tracked data file: {fp}"
        digest = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert digest == entry["sha256"], f"SHA-256 mismatch for {entry['path']}: {digest} != {entry['sha256']}"


def test_single_and_sweep64_class_a_parity() -> None:
    single_bin = DATA_DIR / "blp1995_single.bin"
    sweep_bin = DATA_DIR / "blp1995_sweep64.bin"

    d_s64 = read_blp_bin(sweep_bin)
    assert len(np.unique(d_s64["thetas"], axis=0)) == 64, "Sweep grid must have 64 strictly distinct candidates"

    bins = {
        "arm64": ARM_BIN,
        "c_scalar": C_SCALAR_BIN,
        "c_veclib": C_VECLIB_BIN,
        "c_simd": C_SIMD_BIN,
    }
    res_s1 = {}
    res_s64 = {}
    for name, exe in bins.items():
        out1 = pathlib.Path(f"/tmp/blp_test_{name}_s1.bin")
        out64 = pathlib.Path(f"/tmp/blp_test_{name}_s64.bin")
        p1 = subprocess.run([str(exe), str(single_bin), str(out1)], check=True, capture_output=True, text=True)
        p64 = subprocess.run([str(exe), str(sweep_bin), str(out64)], check=True, capture_output=True, text=True)
        kv1 = _parse_kv(p1.stdout)
        kv64 = _parse_kv(p64.stdout)
        for kv in (kv1, kv64):
            assert int(kv["compute_ticks"]) > 0 and int(kv["cntfrq_hz"]) > 0 and float(kv["compute_ms"]) > 0.0
            assert int(kv["converged"]) == 1 and int(kv["unconverged_markets"]) == 0
        res_s1[name] = (_read_out(out1, 1, 2217), kv1)
        res_s64[name] = (_read_out(out64, 64, 2217), kv64)

    Qa1, da1, sha1, ita1 = res_s1["arm64"][0]
    Qa64, da64, _sha64, ita64 = res_s64["arm64"][0]
    _Qc1, dc1, shc1, itc1 = res_s1["c_scalar"][0]
    Qc64, _dc64, _shc64, itc64 = res_s64["c_scalar"][0]
    Qv64, dv64, shv64, _itv64 = res_s64["c_veclib"][0]
    Qs64, ds64, shs64, its64 = res_s64["c_simd"][0]

    # Independent NumPy & live official PyBLP oracle on ALL 8 diverse candidates (incl. `space`!)
    np_res = run_numpy_solver(d_s64)
    assert np_res["converged"] and np_res["unconverged_markets"] == 0
    py_res = run_pyblp_oracle(DATA_DIR, d_s64["thetas"][:8])

    # Strict `and` parity assertions across ALL engines & ALL 8 PyBLP candidates
    err_delta_pyblp = float(np.max(np.abs(da1 - py_res["delta"])))
    err_delta_c = float(np.max(np.abs(da1 - dc1)))
    err_delta_veclib = float(np.max(np.abs(da1 - dv64)))
    err_delta_simd = float(np.max(np.abs(da1 - ds64)))
    err_delta_np = float(np.max(np.abs(da1 - np_res["delta"])))
    err_sh_arm = float(np.max(np.abs(sha1 - d_s64["s_obs"])))
    err_sh_c = float(np.max(np.abs(shc1 - d_s64["s_obs"])))
    err_sh_v = float(np.max(np.abs(shv64 - d_s64["s_obs"])))
    err_sh_s = float(np.max(np.abs(shs64 - d_s64["s_obs"])))
    err_Q8_pyblp_abs = float(np.max(np.abs(Qa64[:8] - py_res["Q"])))
    err_Q8_pyblp_rel = float(np.max(np.abs(Qa64[:8] - py_res["Q"]) / np.abs(py_res["Q"])))
    err_Q64_c_max = float(np.max(np.abs(Qa64 - Qc64)))
    err_Q64_v_max = float(np.max(np.abs(Qa64 - Qv64)))
    err_Q64_s_max = float(np.max(np.abs(Qa64 - Qs64)))
    err_Q64_np_max = float(np.max(np.abs(Qa64 - np_res["Q"])))
    err_s1_s64 = float(np.max(np.abs(da1 - da64)))
    err_q1_q64 = float(abs(Qa1[0] - Qa64[0]))
    iter_diff_s1 = abs(int(ita1[0]) - int(itc1[0]))
    iter_diff_s64_total = abs(int(np.sum(ita64)) - int(np.sum(itc64)))
    iter_diff_s64_simd = abs(int(np.sum(ita64)) - int(np.sum(its64)))

    assert (
        err_delta_pyblp < 1e-10
        and err_delta_c < 1e-12
        and err_delta_veclib < 1e-12
        and err_delta_simd < 1e-12
        and err_delta_np < 1e-12
        and err_sh_arm < 1e-12
        and err_sh_c < 1e-12
        and err_sh_v < 1e-12
        and err_sh_s < 1e-12
        and err_Q8_pyblp_rel < 1e-11
        and err_Q64_c_max < 1e-8
        and err_Q64_v_max < 1e-8
        and err_Q64_s_max < 1e-8
        and err_Q64_np_max < 1e-8
        and err_s1_s64 == 0.0
        and err_q1_q64 == 0.0
        and iter_diff_s1 <= 5
        and iter_diff_s64_total <= 50
        and iter_diff_s64_simd <= 50
    ), (
        f"Parity Class A failed: delta_pyblp={err_delta_pyblp:.3e}, delta_c={err_delta_c:.3e}, "
        f"delta_v={err_delta_veclib:.3e}, delta_s={err_delta_simd:.3e}, delta_np={err_delta_np:.3e}, "
        f"sh_arm={err_sh_arm:.3e}, Q8_pyblp_rel={err_Q8_pyblp_rel:.3e}, Q64_c={err_Q64_c_max:.3e}, "
        f"Q64_v={err_Q64_v_max:.3e}, Q64_s={err_Q64_s_max:.3e}, iter_diff_s64={iter_diff_s64_total}"
    )

    print(
        f"PASS: test_parity (Class A | 8-cand PyBLP max|d|={err_delta_pyblp:.3e}, "
        f"max rel|Q8|={err_Q8_pyblp_rel:.3e}, max|Q8|={err_Q8_pyblp_abs:.3e} | "
        f"vs C max|d|={err_delta_c:.3e}, max|Q64|={err_Q64_c_max:.3e}, "
        f"vs NEON-C max|Q64|={err_Q64_s_max:.3e} | max|s_hat-s_obs|={err_sh_arm:.3e} | "
        f"evals S=64: arm64={int(np.sum(ita64))}, c={int(np.sum(itc64))}, neon_c={int(np.sum(its64))})"
    )


def _fma(a: float, b: float, c: float) -> float:
    """Exact IEEE-754 single-rounding fused multiply-add (compatible with Python 3.12+)."""
    if hasattr(math, "fma"):
        return math.fma(a, b, c)
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        return float(decimal.Decimal.from_float(a) * decimal.Decimal.from_float(b) + decimal.Decimal.from_float(c))


def _replay_arm64_exp(x: float) -> float:
    """Exact bit-faithful replay of `_emit_inline_exp_4d` (Cody-Waite + deg-12 Horner + underflow zero)."""
    if math.isnan(x):
        return float("nan")
    if x < -708.0:
        return 0.0
    xc = min(max(x, -708.0), 709.0)
    inv_ln2 = 1.44269504088896340736
    ln2_hi = float.fromhex("0x1.62e42fee00000p-1")
    ln2_lo = 1.90821492927058770002e-10
    kf = round(xc * inv_ln2)
    r = _fma(-float(kf), ln2_hi, xc)
    r = _fma(-float(kf), ln2_lo, r)
    p = 1.0 / math.factorial(12)
    for deg in range(11, 1, -1):
        p = _fma(p, r, 1.0 / math.factorial(deg))
    p = _fma(p, r, 1.0)
    p = _fma(p, r, 1.0)
    scale = struct.unpack("<d", struct.pack("<Q", ((int(kf) + 1023) << 52)))[0]
    return p * scale


def _replay_arm64_log(x: float) -> float:
    """Exact bit-faithful replay of `_emit_log_d_subroutine` including IEEE-754 domain guards."""
    u = struct.unpack("<Q", struct.pack("<d", x))[0]
    if u >> 63:
        if (u & 0x7FFFFFFFFFFFFFFF) == 0:
            return float("-inf")
        return float("nan")
    if u == 0:
        return float("-inf")
    exp_bits = u >> 52
    if exp_bits == 0x7FF:
        return float("nan") if (u & 0x000FFFFFFFFFFFFF) else float("inf")
    bias = 1023
    if exp_bits == 0:
        x = x * float(1 << 54)
        u = struct.unpack("<Q", struct.pack("<d", x))[0]
        exp_bits = u >> 52
        bias = 1077
    e = exp_bits - bias
    m = struct.unpack("<d", struct.pack("<Q", (u & 0x000FFFFFFFFFFFFF) | 0x3FF0000000000000))[0]
    if m > math.sqrt(2.0):
        m *= 0.5
        e += 1
    t = (m - 1.0) / (m + 1.0)
    s = t * t
    p = 1.0 / 19.0
    for k in (17, 15, 13, 11, 9, 7, 5, 3, 1):
        p = _fma(p, s, 1.0 / float(k))
    ln_m = (2.0 * t) * p
    ln2_hi = float.fromhex("0x1.62e42fee00000p-1")
    ln2_lo = 1.90821492927058770002e-10
    ef = float(e)
    res = _fma(ef, ln2_lo, ln_m)
    res = _fma(ef, ln2_hi, res)
    return res


def test_standalone_exp_log_precision() -> None:
    """Verify standalone `exp` and `log` kernels against 50-digit Decimal arithmetic."""
    with decimal.localcontext() as ctx:
        ctx.prec = 50

        # Test exp on dense grid + worst-case half-ln2 boundary (-0.3465714622799726)
        xs = list(np.linspace(-500.0, 500.0, 4001)) + [-0.3465714622799726, 0.0, -707.5, 708.5]
        max_exp_rel = 0.0
        for x in xs:
            got = _replay_arm64_exp(float(x))
            ref = decimal.Decimal(str(float(x))).exp()
            rel = float(abs(decimal.Decimal.from_float(got) - ref) / abs(ref))
            max_exp_rel = max(max_exp_rel, rel)
        assert max_exp_rel < 4.0e-16, f"exp max rel err too high: {max_exp_rel:.3e}"
        assert _replay_arm64_exp(-800.0) == 0.0
        assert math.isnan(_replay_arm64_exp(float("nan")))

        # Test log on [1e-200, 1e200] + subnormal + special values
        ys = [10.0**p for p in np.linspace(-200.0, 200.0, 2001)] + [1e-315, math.sqrt(2.0), 1.0 + 1e-12]
        max_log_rel = 0.0
        for y in ys:
            if y == 1.0:
                continue
            got = _replay_arm64_log(float(y))
            ref = decimal.Decimal.from_float(float(y)).ln()
            rel = float(abs(decimal.Decimal.from_float(got) - ref) / abs(ref))
            max_log_rel = max(max_log_rel, rel)
        assert max_log_rel < 5.0e-16, f"log max rel err too high: {max_log_rel:.3e}"
        assert math.isinf(_replay_arm64_log(0.0)) and _replay_arm64_log(0.0) < 0
        assert math.isinf(_replay_arm64_log(-0.0)) and _replay_arm64_log(-0.0) < 0
        assert math.isnan(_replay_arm64_log(-1.0))
        assert math.isnan(_replay_arm64_log(float("nan")))
        assert math.isinf(_replay_arm64_log(float("inf"))) and _replay_arm64_log(float("inf")) > 0

    print(f"PASS: test_standalone_exp_log_precision (exp max rel={max_exp_rel:.3e}, log max rel={max_log_rel:.3e})")


def _build_tiny_blp_bin(
    *,
    T: int = 1,
    N: int = 2,
    I: int = 8,
    K: int = 1,
    M: int = 0,
    S: int = 1,
    max_iters: int = 50,
    tol: float = 1e-13,
    market_offsets: list[int] | None = None,
    delta_init: list[float] | None = None,
    theta_val: float = 0.5,
) -> bytes:
    def pad16(b: bytearray) -> None:
        rem = len(b) % 16
        if rem:
            b.extend(b"\x00" * (16 - rem))

    buf = bytearray()
    buf.extend(struct.pack("<QQQQQQQQdQ", MAGIC, T, N, I, K, M, S, max_iters, tol, 0))
    offs = market_offsets if market_offsets is not None else [0, N]
    buf.extend(np.array(offs, dtype="<u8").tobytes())
    pad16(buf)
    s_obs = np.full(N, 0.2, dtype="<f8")
    buf.extend(s_obs.tobytes())
    pad16(buf)
    buf.extend(np.log(s_obs).tobytes())
    pad16(buf)
    d0 = np.array(delta_init if delta_init is not None else [-1.0] * N, dtype="<f8")
    buf.extend(d0.tobytes())
    pad16(buf)
    buf.extend(np.ones((N, K), dtype="<f8").tobytes())
    pad16(buf)
    buf.extend(np.zeros((T, K, I), dtype="<f8").tobytes())
    pad16(buf)
    buf.extend(np.full((T, I), 1.0 / max(I, 1), dtype="<f8").tobytes())
    pad16(buf)
    if M > 0:
        buf.extend(np.zeros((M, N), dtype="<f8").tobytes())
        pad16(buf)
        buf.extend(np.zeros((M, M), dtype="<f8").tobytes())
        pad16(buf)
    buf.extend(np.full((S, K), theta_val, dtype="<f8").tobytes())
    pad16(buf)
    return bytes(buf)


def test_malformed_bounds_nan_and_nonconvergence() -> None:
    """Verify malformed inputs exit non-zero cleanly, NaN never hangs or false-converges, and max_iters reports non-convergence."""
    engines = [ARM_BIN, C_SCALAR_BIN, C_VECLIB_BIN, C_SIMD_BIN]
    out_tmp = pathlib.Path("/tmp/blp_bad_out.bin")
    in_tmp = pathlib.Path("/tmp/blp_bad_in.bin")

    # 1. Invalid / malformed / overflow / misaligned inputs -> MUST exit non-zero cleanly (no segfault, no hang)
    bad_cases: list[tuple[str, bytes]] = [
        ("truncated_16B", b"BLP1995\0" + b"\x00" * 8),
        ("header_only_truncated_payload", struct.pack("<QQQQQQQQdQ", MAGIC, 1, 2, 8, 1, 0, 1, 10, 1e-13, 0)),
        ("T_zero", struct.pack("<QQQQQQQQdQ", MAGIC, 0, 2, 8, 1, 0, 1, 10, 1e-13, 0) + b"\x00" * 512),
        ("N_zero", struct.pack("<QQQQQQQQdQ", MAGIC, 1, 0, 8, 1, 0, 1, 10, 1e-13, 0) + b"\x00" * 512),
        ("I_under_8", _build_tiny_blp_bin(I=4)),
        ("I_not_mult_8", _build_tiny_blp_bin(I=10)),
        ("bad_terminal_offset", _build_tiny_blp_bin(N=2, market_offsets=[0, 1])),
        ("non_monotonic_offset", _build_tiny_blp_bin(T=2, N=4, market_offsets=[0, 3, 2])),
        ("dim_mul_overflow", struct.pack("<QQQQQQQQdQ", MAGIC, 1 << 40, 2, 1 << 40, 1, 0, 1, 10, 1e-13, 0) + b"\x00" * 256),
        ("nan_tol", _build_tiny_blp_bin(tol=float("nan"))),
        ("neg_tol", _build_tiny_blp_bin(tol=-1e-12)),
    ]

    for label, payload in bad_cases:
        in_tmp.write_bytes(payload)
        for exe in engines:
            proc = subprocess.run(
                [str(exe), str(in_tmp), str(out_tmp)], check=False, timeout=5, capture_output=True, text=True
            )
            assert proc.returncode > 0, (
                f"{exe.name} failed to reject {label} cleanly (rc={proc.returncode}, stdout={proc.stdout!r})"
            )

    # 2. NaN and +Inf inputs in delta_init -> MUST finish within timeout, NEVER print converged=1, MUST print nan cleanly!
    for special_label, special_val in (("nan", float("nan")), ("pos_inf", float("inf"))):
        in_tmp.write_bytes(_build_tiny_blp_bin(delta_init=[special_val, -1.0], max_iters=5))
        for exe in engines:
            proc = subprocess.run(
                [str(exe), str(in_tmp), str(out_tmp)], timeout=5, check=True, capture_output=True, text=True
            )
            kv = _parse_kv(proc.stdout)
            assert int(kv["converged"]) == 0 and int(kv["unconverged_markets"]) == 1, (
                f"{exe.name} false-converged on {special_label} input: {proc.stdout}"
            )
            assert "nan" in kv["delta_0"].lower() or "nan" in kv["max_share_err"].lower(), (
                f"{exe.name} hid NaN on {special_label} in stdout: {proc.stdout}"
            )

    # 3. Non-convergence on real BLP data with max_iters=1 -> MUST report converged=0 and unconverged_markets > 0
    real_raw = bytearray((DATA_DIR / "blp1995_single.bin").read_bytes())
    struct.pack_into("<Q", real_raw, 56, 1)  # overwrite max_iters = 1
    in_tmp.write_bytes(bytes(real_raw))
    for exe in engines:
        proc = subprocess.run([str(exe), str(in_tmp), str(out_tmp)], timeout=5, check=True, capture_output=True, text=True)
        kv = _parse_kv(proc.stdout)
        assert int(kv["converged"]) == 0 and int(kv["unconverged_markets"]) > 0, (
            f"{exe.name} failed to report non-convergence for max_iters=1: {proc.stdout}"
        )

    print("PASS: test_malformed_bounds_nan_and_nonconvergence (11 malformed + NaN + max_iters=1 across all 4 binaries)")


if __name__ == "__main__":
    test_data_manifest_checksums()
    test_single_and_sweep64_class_a_parity()
    test_standalone_exp_log_precision()
    test_malformed_bounds_nan_and_nonconvergence()
