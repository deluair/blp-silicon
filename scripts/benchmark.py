"""Rigorous multi-trial benchmark & parity harness for `blp-silicon`.

Compares SIX engines on identical canonical BLP (1995) US Automobile workloads
(official PyBLP tutorial specification including `space` random coefficient):
  1. `dist/blp_arm64`           — Raw ARM64+NEON machine code (zero compiler/libc/libm)
  2. `baselines/c/blp_c_simd`   — Equally-vectorized NEON-intrinsics inline-exp C (`clang -O3`)
  3. `baselines/c/blp_c_veclib` — Strict-IEEE vector-libm C (`clang -O3 -fveclib=Darwin_libsystem_m`)
  4. `baselines/c/blp_c`        — Strict-IEEE scalar-libm C (`clang -O3 -mcpu=native`)
  5. `NumPy (Accelerate)`       — Vectorized Python NumPy SQUAREM-3 (matched work, no extra share calls)
  6. `PyBLP (official)`         — Conlon & Gortmaker (2020) production Python solver
                                  (warmed >=3-trial medians for S=1 contraction, S=1 `Optimization("return")`,
                                   and S=8 contraction; linear 8x extrapolation to S=64 explicitly labeled)

Computes Parity Class dynamically from measured error bounds and records exact
iteration-count telemetry across every engine.
"""

from __future__ import annotations

import json
import pathlib
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "baselines" / "python"))

from blp_oracle import (
    read_blp_bin,
    run_numpy_solver,
    solve_market_plain,
    solve_market_squarem,
    theta_to_pyblp_sigma_pi,
)


def _parse_kv_stdout(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        for tok in line.strip().split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                out[k] = v
    return out


def bench_binary(exe: pathlib.Path, inp: pathlib.Path, outp: pathlib.Path, warmup: int, trials: int) -> dict:
    for _ in range(warmup):
        subprocess.run([str(exe), str(inp), str(outp)], check=True, capture_output=True)

    compute_list: list[float] = []
    wall_list: list[float] = []
    last_kv: dict[str, str] = {}
    for _ in range(trials):
        t0 = time.perf_counter()
        proc = subprocess.run([str(exe), str(inp), str(outp)], check=True, capture_output=True, text=True)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        kv = _parse_kv_stdout(proc.stdout)
        compute_list.append(float(kv["compute_ms"]))
        wall_list.append(wall_ms)
        last_kv = kv

    return {
        "compute_ms_median": statistics.median(compute_list),
        "compute_ms_min": min(compute_list),
        "compute_ms_all": compute_list,
        "wall_ms_median": statistics.median(wall_list),
        "wall_ms_min": min(wall_list),
        "total_evals": int(last_kv["total_evals"]),
        "unconverged_markets": int(last_kv["unconverged_markets"]),
        "converged": int(last_kv["converged"]) == 1,
        "Q0": float(last_kv["Q0"]),
        "Q_min": float(last_kv["Q_min"]),
        "max_share_err": float(last_kv["max_share_err"]),
        "cntfrq_hz": int(last_kv["cntfrq_hz"]),
        "stdout": last_kv,
    }


def read_out_bin(path: pathlib.Path, S: int, N: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    Q = np.frombuffer(raw, dtype="<f8", count=S, offset=0).copy()
    delta = np.frombuffer(raw, dtype="<f8", count=N, offset=S * 8).copy()
    shares = np.frombuffer(raw, dtype="<f8", count=N, offset=(S + N) * 8).copy()
    iters = np.frombuffer(raw, dtype="<u8", count=S, offset=(S + 2 * N) * 8).copy()
    return Q, delta, shares, iters


def bench_pyblp_all(
    data_dir: pathlib.Path,
    thetas: np.ndarray,
    trials_s1: int = 3,
    trials_s8: int = 3,
) -> dict:
    """Measure PyBLP with warmed >=3-trial medians on canonical BLP (1995) (incl. `space`)."""
    import pyblp
    from pyblp.markets.problem_market import ProblemMarket
    from pyblp.parameters import Parameters

    pyblp.options.verbose = False
    product_data = pd.read_csv(data_dir / "blp_products.csv")
    agent_data = pd.read_csv(data_dir / "blp_agents.csv")
    product_formulations = (
        pyblp.Formulation("1 + hpwt + air + mpd + space"),
        pyblp.Formulation("1 + prices + hpwt + air + mpd + space"),
    )
    agent_formulation = pyblp.Formulation("0 + I(1 / income)")
    problem = pyblp.Problem(product_formulations, product_data, agent_formulation, agent_data)

    sigma0, pi0 = theta_to_pyblp_sigma_pi(thetas[0])
    it_cfg = pyblp.Iteration("squarem", {"atol": 1e-13, "rtol": 0.0, "max_evaluations": 10000})

    # (a) Problem.solve(method="1s", optimization=Optimization("return")):
    #     evaluates fixed (sigma, pi) with 1-step IV, Jacobian, and robust SE — NO outer optimization.
    _ = problem.solve(
        sigma=sigma0,
        pi=pi0,
        method="1s",
        optimization=pyblp.Optimization("return"),
        iteration=it_cfg,
        finite_differences=False,
    )  # warmup
    solve_times: list[float] = []
    res0 = None
    for _ in range(trials_s1):
        t0 = time.perf_counter()
        res0 = problem.solve(
            sigma=sigma0,
            pi=pi0,
            method="1s",
            optimization=pyblp.Optimization("return"),
            iteration=it_cfg,
            finite_differences=False,
        )
        solve_times.append((time.perf_counter() - t0) * 1000.0)

    assert res0 is not None
    elast = res0.compute_elasticities()
    own_list = []
    for m in sorted(product_data["market_ids"].unique()):
        mask = problem.products.market_ids[:, 0] == m
        jm = int(np.sum(mask))
        own_list.append(np.diag(elast[mask, :jm]))
    own_elast = np.concatenate(own_list)

    # (b) Pure contraction-only timing inside PyBLP (includes ProblemMarket instantiation per candidate)
    def run_pyblp_contraction_once(th: np.ndarray) -> np.ndarray:
        sig, pi = theta_to_pyblp_sigma_pi(th)
        params = Parameters(problem, sigma=sig, pi=pi, allow_linear_nans=True)
        deltas = []
        for t_id in problem.unique_market_ids:
            mkt = ProblemMarket(problem, t_id, params, params.sigma, params.pi, params.rho)
            s = mkt.products.shares
            d0 = np.log(s) - np.log(1.0 - float(np.sum(s)))
            d_t, _, _, _ = mkt.safely_compute_delta(d0, it_cfg, "safe_linear", (1e-300, np.inf))
            deltas.append(d_t[:, 0])
        return np.concatenate(deltas)

    # Warmed S=1 contraction median (>= 3 trials)
    _ = run_pyblp_contraction_once(thetas[0])
    contr_s1_times: list[float] = []
    for _ in range(trials_s1):
        t0 = time.perf_counter()
        _ = run_pyblp_contraction_once(thetas[0])
        contr_s1_times.append((time.perf_counter() - t0) * 1000.0)

    # Warmed S=8 diverse-candidate contraction median (>= 3 trials, NEVER 1 run!)
    for s in range(8):
        _ = run_pyblp_contraction_once(thetas[s])
    contr_s8_times: list[float] = []
    for _ in range(trials_s8):
        t0 = time.perf_counter()
        for s in range(8):
            _ = run_pyblp_contraction_once(thetas[s])
        contr_s8_times.append((time.perf_counter() - t0) * 1000.0)
    contr_s8_median = statistics.median(contr_s8_times)

    # Exact PyBLP 1-step GMM objectives on ALL 8 diverse candidates (atol=1e-14 oracle)
    Q_pyblp_8: list[float] = []
    for s in range(8):
        sig, pi = theta_to_pyblp_sigma_pi(thetas[s])
        rs = problem.solve(
            sigma=sig,
            pi=pi,
            method="1s",
            optimization=pyblp.Optimization("return"),
            iteration=pyblp.Iteration("squarem", {"atol": 1e-14, "rtol": 0.0, "max_evaluations": 10000}),
            finite_differences=False,
        )
        Q_pyblp_8.append(float(rs.objective))

    return {
        "pyblp_version": pyblp.__version__,
        "solve_s1_ms_median": statistics.median(solve_times),
        "solve_s1_trials": trials_s1,
        "contraction_s1_ms_median": statistics.median(contr_s1_times),
        "contraction_s1_trials": trials_s1,
        "contraction_s8_ms_median": contr_s8_median,
        "contraction_s8_ms_all": contr_s8_times,
        "contraction_s8_trials": trials_s8,
        "contraction_s64_est_ms": contr_s8_median * 8.0,
        "contraction_s8_inversions_per_sec": 8.0 / (contr_s8_median / 1000.0),
        "delta0": res0.delta[:, 0],
        "beta0": res0.beta[:, 0],
        "Q0": float(res0.objective),
        "Q_first8": np.array(Q_pyblp_8, dtype=np.float64),
        "own_elast": own_elast,
    }


def _classify_parity(p: dict) -> str:
    """Dynamically determine Parity Class from measured error receipts (never hardcoded)."""
    if (
        p["arm64_unconverged_markets"] == 0
        and p["arm64_vs_pyblp_max_abs_delta"] < 1e-10
        and p["arm64_vs_pyblp_max_rel_Q_first8"] < 1e-11
        and p["arm64_vs_c_scalar_max_abs_delta"] < 1e-12
        and p["arm64_vs_c_veclib_max_abs_delta"] < 1e-12
        and p["arm64_vs_c_simd_max_abs_delta"] < 1e-12
        and p["arm64_vs_numpy_max_abs_delta"] < 1e-12
        and p["arm64_max_share_err"] < 1e-12
        and p["arm64_vs_c_scalar_max_abs_Q_all64"] < 1e-8
        and p["arm64_vs_c_simd_max_abs_Q_all64"] < 1e-8
    ):
        return "A"
    return "FAIL"


def main() -> None:
    data_dir = ROOT / "data"
    arm_exe = ROOT / "dist" / "blp_arm64"
    c_scalar_exe = ROOT / "baselines" / "c" / "blp_c"
    c_veclib_exe = ROOT / "baselines" / "c" / "blp_c_veclib"
    c_simd_exe = ROOT / "baselines" / "c" / "blp_c_simd"
    single_bin = data_dir / "blp1995_single.bin"
    sweep_bin = data_dir / "blp1995_sweep64.bin"

    # 1. Benchmark all 4 native binaries (S=1 and S=64)
    arm_s1 = bench_binary(arm_exe, single_bin, pathlib.Path("/tmp/blp_b_arm_s1.bin"), warmup=3, trials=9)
    csimd_s1 = bench_binary(c_simd_exe, single_bin, pathlib.Path("/tmp/blp_b_csimd_s1.bin"), warmup=3, trials=9)
    cveclib_s1 = bench_binary(c_veclib_exe, single_bin, pathlib.Path("/tmp/blp_b_cveclib_s1.bin"), warmup=3, trials=9)
    cscalar_s1 = bench_binary(c_scalar_exe, single_bin, pathlib.Path("/tmp/blp_b_cscalar_s1.bin"), warmup=3, trials=9)

    out_arm_s64 = pathlib.Path("/tmp/blp_b_arm_s64.bin")
    out_csimd_s64 = pathlib.Path("/tmp/blp_b_csimd_s64.bin")
    out_cveclib_s64 = pathlib.Path("/tmp/blp_b_cveclib_s64.bin")
    out_cscalar_s64 = pathlib.Path("/tmp/blp_b_cscalar_s64.bin")

    arm_s64 = bench_binary(arm_exe, sweep_bin, out_arm_s64, warmup=2, trials=5)
    csimd_s64 = bench_binary(c_simd_exe, sweep_bin, out_csimd_s64, warmup=2, trials=5)
    cveclib_s64 = bench_binary(c_veclib_exe, sweep_bin, out_cveclib_s64, warmup=2, trials=5)
    cscalar_s64 = bench_binary(c_scalar_exe, sweep_bin, out_cscalar_s64, warmup=2, trials=5)

    # 2. Benchmark NumPy matched solver (S=1 and S=64, without extra uncounted share calls!)
    d_s1 = read_blp_bin(single_bin)
    d_s64 = read_blp_bin(sweep_bin)

    _ = run_numpy_solver(d_s1)  # warmup
    np_s1_times = [run_numpy_solver(d_s1)["compute_ms"] for _ in range(7)]

    _ = run_numpy_solver(d_s64)  # warmup
    np_s64_runs = [run_numpy_solver(d_s64) for _ in range(3)]
    np_s64_times = [r["compute_ms"] for r in np_s64_runs]
    np_s64_res = np_s64_runs[-1]

    # 3. Benchmark & verify live PyBLP oracle (>= 3 warmed trials for S=1 AND S=8!)
    py_res = bench_pyblp_all(data_dir, d_s64["thetas"], trials_s1=3, trials_s8=3)

    # 4. Exact parity comparisons
    Qa_s64, da_s64, sha_s64, ita_s64 = read_out_bin(out_arm_s64, 64, 2217)
    Qc_s64, dc_s64, shc_s64, itc_s64 = read_out_bin(out_cscalar_s64, 64, 2217)
    Qv_s64, dv_s64, _shv_s64, _itv_s64 = read_out_bin(out_cveclib_s64, 64, 2217)
    Qs_s64, ds_s64, shs_s64, its_s64 = read_out_bin(out_csimd_s64, 64, 2217)

    parity = {
        "arm64_unconverged_markets": arm_s64["unconverged_markets"],
        "arm64_vs_pyblp_max_abs_delta": float(np.max(np.abs(da_s64 - py_res["delta0"]))),
        "arm64_vs_pyblp_max_rel_delta": float(
            np.max(np.abs(da_s64 - py_res["delta0"]) / np.maximum(np.abs(py_res["delta0"]), 1e-12))
        ),
        "arm64_vs_pyblp_abs_Q0": float(abs(Qa_s64[0] - py_res["Q0"])),
        "arm64_vs_pyblp_max_abs_Q_first8": float(np.max(np.abs(Qa_s64[:8] - py_res["Q_first8"]))),
        "arm64_vs_pyblp_max_rel_Q_first8": float(
            np.max(np.abs(Qa_s64[:8] - py_res["Q_first8"]) / np.abs(py_res["Q_first8"]))
        ),
        "arm64_vs_c_scalar_max_abs_delta": float(np.max(np.abs(da_s64 - dc_s64))),
        "arm64_vs_c_veclib_max_abs_delta": float(np.max(np.abs(da_s64 - dv_s64))),
        "arm64_vs_c_simd_max_abs_delta": float(np.max(np.abs(da_s64 - ds_s64))),
        "arm64_vs_c_scalar_max_abs_Q_all64": float(np.max(np.abs(Qa_s64 - Qc_s64))),
        "arm64_vs_c_scalar_max_rel_Q_all64": float(
            np.max(np.abs(Qa_s64 - Qc_s64) / np.maximum(np.abs(Qc_s64), 1e-12))
        ),
        "arm64_vs_c_veclib_max_abs_Q_all64": float(np.max(np.abs(Qa_s64 - Qv_s64))),
        "arm64_vs_c_simd_max_abs_Q_all64": float(np.max(np.abs(Qa_s64 - Qs_s64))),
        "arm64_vs_numpy_max_abs_delta": float(np.max(np.abs(da_s64 - np_s64_res["delta"]))),
        "arm64_vs_numpy_max_abs_Q_all64": float(np.max(np.abs(Qa_s64 - np_s64_res["Q"]))),
        "arm64_max_share_err": float(np.max(np.abs(sha_s64 - d_s64["s_obs"]))),
        "c_scalar_max_share_err": float(np.max(np.abs(shc_s64 - d_s64["s_obs"]))),
        "c_simd_max_share_err": float(np.max(np.abs(shs_s64 - d_s64["s_obs"]))),
        "max_abs_iter_diff_arm64_vs_c_scalar": int(np.max(np.abs(ita_s64.astype(np.int64) - itc_s64.astype(np.int64)))),
        "max_abs_iter_diff_arm64_vs_c_simd": int(np.max(np.abs(ita_s64.astype(np.int64) - its_s64.astype(np.int64)))),
    }
    parity["parity_class"] = _classify_parity(parity)
    assert parity["parity_class"] == "A", f"Benchmark parity check did not reach Class A: {parity}"

    # 5. Record convergence trace on largest market (1988, J=150)
    offs = d_s1["market_offsets"]
    market_Js = [int(offs[t + 1] - offs[t]) for t in range(20)]
    t_max = int(np.argmax(market_Js))
    a, b = int(offs[t_max]), int(offs[t_max + 1])
    _, _, sq_evals, sq_trace, sq_conv = solve_market_squarem(
        d_s1["delta_init"][a:b],
        d_s1["X2"][a:b],
        d_s1["V"][t_max],
        d_s1["W_agents"][t_max],
        d_s1["log_s_obs"][a:b],
        d_s1["thetas"][0],
        2000,
        1e-13,
        record_trace=True,
    )
    assert sq_conv
    _, pl_evals, pl_trace = solve_market_plain(
        d_s1["delta_init"][a:b],
        d_s1["X2"][a:b],
        d_s1["V"][t_max],
        d_s1["W_agents"][t_max],
        d_s1["log_s_obs"][a:b],
        d_s1["thetas"][0],
        2000,
        1e-13,
    )

    np.savez(
        data_dir / "plot_data.npz",
        own_elast=py_res["own_elast"],
        delta0=da_s64,
        Q_sweep64=Qa_s64,
        sq_trace=np.array(sq_trace, dtype=np.float64),
        pl_trace=np.array(pl_trace, dtype=np.float64),
    )

    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    arm1 = arm_s1["compute_ms_median"]
    arm64 = arm_s64["compute_ms_median"]
    np1 = statistics.median(np_s1_times)
    np64 = statistics.median(np_s64_times)

    summary = {
        "hardware": {
            "cpu": cpu_brand,
            "arch": platform.machine(),
            "os": platform.platform(),
            "pyblp_version": py_res["pyblp_version"],
            "arm64_binary_bytes": arm_exe.stat().st_size,
        },
        "specification": {
            "name": "Canonical BLP (1995) / PyBLP Tutorial (incl. space random coefficient)",
            "X1": ["1", "hpwt", "air", "mpd", "space"],
            "X2_pyblp": ["1", "prices", "hpwt", "air", "mpd", "space"],
            "sigma_diag": [3.612, 0.0, 4.628, 1.818, 1.05, 2.056],
            "pi_price_inv_income": -43.501,
            "distinct_sweep_candidates": 64,
        },
        "single_solve_S1": {
            "arm64_neon_compute_ms": arm1,
            "arm64_neon_wall_ms": arm_s1["wall_ms_median"],
            "c_neon_simd_compute_ms": csimd_s1["compute_ms_median"],
            "c_neon_simd_wall_ms": csimd_s1["wall_ms_median"],
            "c_veclib_compute_ms": cveclib_s1["compute_ms_median"],
            "c_veclib_wall_ms": cveclib_s1["wall_ms_median"],
            "c_scalar_compute_ms": cscalar_s1["compute_ms_median"],
            "c_scalar_wall_ms": cscalar_s1["wall_ms_median"],
            "numpy_compute_ms": np1,
            "pyblp_contraction_ms": py_res["contraction_s1_ms_median"],
            "pyblp_return_solve_ms": py_res["solve_s1_ms_median"],
            "speedup_vs_c_neon_simd": csimd_s1["compute_ms_median"] / arm1,
            "speedup_vs_c_veclib": cveclib_s1["compute_ms_median"] / arm1,
            "speedup_vs_c_scalar": cscalar_s1["compute_ms_median"] / arm1,
            "speedup_vs_numpy": np1 / arm1,
            "speedup_vs_pyblp_contraction": py_res["contraction_s1_ms_median"] / arm1,
            "speedup_vs_pyblp_return_solve": py_res["solve_s1_ms_median"] / arm1,
            "total_evals_arm64": arm_s1["total_evals"],
            "total_evals_c_simd": csimd_s1["total_evals"],
            "total_evals_c_veclib": cveclib_s1["total_evals"],
            "total_evals_c_scalar": cscalar_s1["total_evals"],
        },
        "gmm_sweep_S64": {
            "arm64_neon_compute_ms": arm64,
            "arm64_neon_wall_ms": arm_s64["wall_ms_median"],
            "c_neon_simd_compute_ms": csimd_s64["compute_ms_median"],
            "c_neon_simd_wall_ms": csimd_s64["wall_ms_median"],
            "c_veclib_compute_ms": cveclib_s64["compute_ms_median"],
            "c_veclib_wall_ms": cveclib_s64["wall_ms_median"],
            "c_scalar_compute_ms": cscalar_s64["compute_ms_median"],
            "c_scalar_wall_ms": cscalar_s64["wall_ms_median"],
            "numpy_compute_ms": np64,
            "pyblp_contraction_s8_ms_median": py_res["contraction_s8_ms_median"],
            "pyblp_contraction_s8_trials": py_res["contraction_s8_trials"],
            "pyblp_contraction_s64_extrap_ms": py_res["contraction_s64_est_ms"],
            "pyblp_contraction_s8_inversions_per_sec": py_res["contraction_s8_inversions_per_sec"],
            "speedup_vs_c_neon_simd": csimd_s64["compute_ms_median"] / arm64,
            "speedup_vs_c_veclib": cveclib_s64["compute_ms_median"] / arm64,
            "speedup_vs_c_scalar": cscalar_s64["compute_ms_median"] / arm64,
            "speedup_vs_numpy": np64 / arm64,
            "speedup_vs_pyblp_contraction_est": py_res["contraction_s64_est_ms"] / arm64,
            "total_evals_arm64": arm_s64["total_evals"],
            "total_evals_c_simd": csimd_s64["total_evals"],
            "total_evals_c_veclib": cveclib_s64["total_evals"],
            "total_evals_c_scalar": cscalar_s64["total_evals"],
            "total_evals_numpy": int(np.sum(np_s64_res["iters"])),
            "arm64_inversions_per_sec": 64.0 / (arm64 / 1000.0),
            "c_simd_inversions_per_sec": 64.0 / (csimd_s64["compute_ms_median"] / 1000.0),
            "c_veclib_inversions_per_sec": 64.0 / (cveclib_s64["compute_ms_median"] / 1000.0),
            "c_scalar_inversions_per_sec": 64.0 / (cscalar_s64["compute_ms_median"] / 1000.0),
            "numpy_inversions_per_sec": 64.0 / (np64 / 1000.0),
            "arm64_evals_per_sec": arm_s64["total_evals"] / (arm64 / 1000.0),
            "c_simd_evals_per_sec": csimd_s64["total_evals"] / (csimd_s64["compute_ms_median"] / 1000.0),
            "c_veclib_evals_per_sec": cveclib_s64["total_evals"] / (cveclib_s64["compute_ms_median"] / 1000.0),
            "c_scalar_evals_per_sec": cscalar_s64["total_evals"] / (cscalar_s64["compute_ms_median"] / 1000.0),
            "numpy_evals_per_sec": int(np.sum(np_s64_res["iters"])) / (np64 / 1000.0),
        },
        "parity": parity,
        "convergence_demo": {
            "market_index": t_max,
            "market_year": 1971 + t_max,
            "market_J": market_Js[t_max],
            "squarem_evals": sq_evals,
            "plain_evals": pl_evals,
        },
        "economics": {
            "Q0_published": float(Qa_s64[0]),
            "Q_min_sweep64": float(np.min(Qa_s64)),
            "beta_published": [float(x) for x in py_res["beta0"]],
            "own_elast_min": float(np.min(py_res["own_elast"])),
            "own_elast_median": float(np.median(py_res["own_elast"])),
            "own_elast_mean": float(np.mean(py_res["own_elast"])),
            "own_elast_max": float(np.max(py_res["own_elast"])),
        },
    }

    (data_dir / "benchmark_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
