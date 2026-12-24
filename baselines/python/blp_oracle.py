"""Independent Python BLP (1995) reference oracles: NumPy SQUAREM-3 + live PyBLP.

Verifies exact FP64 contraction mapping parity against the official PyBLP BLP (1995)
automobile tutorial specification (including the `space` random coefficient!) and
benchmarks Python baselines on both S=1 and the 64-candidate multi-sigma GMM sweep.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import struct
import time

import numpy as np
import pandas as pd

MAGIC = 0x0035393931504C42


def _align16(off: int) -> int:
    return (off + 15) & ~15


def read_blp_bin(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    magic, T, N, I, K, M, S, max_iters, tol, _ = struct.unpack_from("<QQQQQQQQdQ", raw, 0)
    assert magic == MAGIC, f"Bad magic: {magic:#x}"
    off = 80

    def take(count: int, dtype: np.dtype) -> np.ndarray:
        nonlocal off
        nbytes = count * dtype.itemsize
        arr = np.frombuffer(raw, dtype=dtype, count=count, offset=off).copy()
        off = _align16(off + nbytes)
        return arr

    market_offsets = take(T + 1, np.dtype("<u8"))
    s_obs = take(N, np.dtype("<f8"))
    log_s_obs = take(N, np.dtype("<f8"))
    delta_init = take(N, np.dtype("<f8"))
    X2 = take(N * K, np.dtype("<f8")).reshape(N, K)
    V = take(T * K * I, np.dtype("<f8")).reshape(T, K, I)
    W_agents = take(T * I, np.dtype("<f8")).reshape(T, I)
    M_iv = take(M * N, np.dtype("<f8")).reshape(M, N)
    W_gmm = take(M * M, np.dtype("<f8")).reshape(M, M)
    thetas = take(S * K, np.dtype("<f8")).reshape(S, K)
    return {
        "T": T,
        "N": N,
        "I": I,
        "K": K,
        "M": M,
        "S": S,
        "max_iters": max_iters,
        "tol": tol,
        "market_offsets": market_offsets,
        "s_obs": s_obs,
        "log_s_obs": log_s_obs,
        "delta_init": delta_init,
        "X2": X2,
        "V": V,
        "W_agents": W_agents,
        "M_iv": M_iv,
        "W_gmm": W_gmm,
        "thetas": thetas,
    }


def blp_contract_step(
    delta: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    w: np.ndarray,
    log_s: np.ndarray,
    compute_shares: bool = False,
) -> tuple[np.ndarray, float, np.ndarray | None]:
    """Single BLP contraction map evaluation F(delta) using stabilized exp(delta - d_shift)."""
    if not np.all(np.isfinite(delta)):
        nan_vec = np.full_like(delta, np.nan)
        return nan_vec, float("nan"), (nan_vec if compute_shares else None)
    d_shift = max(0.0, float(np.max(delta)))
    x = np.exp(delta - d_shift)
    s_shift = float(np.exp(-d_shift))
    D = b * s_shift + x @ A
    r = w / D
    phi = A @ r
    with np.errstate(divide="ignore", invalid="ignore"):
        delta_next = log_s - np.log(phi) + d_shift
    diffs = np.abs(delta_next - delta)
    max_diff = float("nan") if not np.all(np.isfinite(diffs)) else float(np.max(diffs))
    shares = (x * phi) if compute_shares else None
    return delta_next, max_diff, shares


def solve_market_squarem(
    delta0: np.ndarray,
    X2_t: np.ndarray,
    V_t: np.ndarray,
    w_t: np.ndarray,
    log_s_t: np.ndarray,
    theta: np.ndarray,
    max_iters: int,
    tol: float,
    record_trace: bool = False,
    compute_shares: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, int, list[float], bool]:
    """Varadhan-Roland (2008) SQUAREM-3 BLP market-share contraction.

    Matches native engines identically: only computes final implied shares when
    `compute_shares=True` (candidate 0), avoiding extra uncounted evaluations.
    """
    mu = (X2_t * theta[None, :]) @ V_t  # (J, I)
    c = np.maximum(0.0, np.max(mu, axis=0))  # (I,)
    A = np.exp(mu - c[None, :])
    b = np.exp(-c)

    delta = delta0.copy()
    evals = 0
    trace: list[float] = []
    converged = False

    for _ in range(max_iters):
        d1, diff1, _ = blp_contract_step(delta, A, b, w_t, log_s_t)
        evals += 1
        if record_trace:
            trace.append(diff1)
        if np.isfinite(diff1) and diff1 <= tol:
            delta = d1
            converged = True
            break

        d2, diff2, _ = blp_contract_step(d1, A, b, w_t, log_s_t)
        evals += 1
        if record_trace:
            trace.append(diff2)
        if np.isfinite(diff2) and diff2 <= tol:
            delta = d2
            converged = True
            break

        r = d1 - delta
        v = (d2 - d1) - r
        rr = float(np.dot(r, r))
        vv = float(np.dot(v, v))
        if not np.isfinite(rr) or not np.isfinite(vv) or vv <= 1e-30:
            delta = d2
            continue

        alpha = -np.sqrt(rr / vv)
        if alpha > -1.0:
            alpha = -1.0
        elif alpha < -64.0:
            alpha = -64.0

        d_try = delta - (2.0 * alpha) * r + (alpha * alpha) * v
        d_new, diff_new, _ = blp_contract_step(d_try, A, b, w_t, log_s_t)
        evals += 1

        if np.isfinite(diff_new) and np.all(np.isfinite(d_new)) and float(np.max(np.abs(d_new))) < 100.0:
            delta = d_new
            if record_trace:
                trace.append(diff_new)
            if diff_new <= tol:
                converged = True
                break
        else:
            delta = d2
            if record_trace:
                trace.append(diff2)

    shares = None
    if compute_shares:
        _, _, shares = blp_contract_step(delta, A, b, w_t, log_s_t, compute_shares=True)
    return delta, shares, evals, trace, converged


def solve_market_plain(
    delta0: np.ndarray,
    X2_t: np.ndarray,
    V_t: np.ndarray,
    w_t: np.ndarray,
    log_s_t: np.ndarray,
    theta: np.ndarray,
    max_iters: int,
    tol: float,
) -> tuple[np.ndarray, int, list[float]]:
    """Plain unaccelerated BLP (1995) fixed-point contraction (for convergence comparison)."""
    mu = (X2_t * theta[None, :]) @ V_t
    c = np.maximum(0.0, np.max(mu, axis=0))
    A = np.exp(mu - c[None, :])
    b = np.exp(-c)

    delta = delta0.copy()
    trace: list[float] = []
    for k in range(1, max_iters + 1):
        delta, diff, _ = blp_contract_step(delta, A, b, w_t, log_s_t)
        trace.append(diff)
        if np.isfinite(diff) and diff <= tol:
            return delta, k, trace
    return delta, max_iters, trace


def run_numpy_solver(data: dict) -> dict:
    T, N, S = data["T"], data["N"], data["S"]
    offs = data["market_offsets"]
    Q_out = np.empty(S, dtype=np.float64)
    iters_out = np.empty(S, dtype=np.uint64)
    delta_first = np.empty(N, dtype=np.float64)
    shares_first = np.empty(N, dtype=np.float64)
    delta_buf = np.empty(N, dtype=np.float64)
    unconverged = 0

    t0 = time.perf_counter()
    for s in range(S):
        theta = data["thetas"][s]
        tot_evals = 0
        for t in range(T):
            a, b = int(offs[t]), int(offs[t + 1])
            d_t, sh_t, ev_t, _, conv_t = solve_market_squarem(
                data["delta_init"][a:b],
                data["X2"][a:b],
                data["V"][t],
                data["W_agents"][t],
                data["log_s_obs"][a:b],
                theta,
                data["max_iters"],
                data["tol"],
                compute_shares=(s == 0),
            )
            if not conv_t:
                unconverged += 1
            delta_buf[a:b] = d_t
            if s == 0:
                delta_first[a:b] = d_t
                assert sh_t is not None
                shares_first[a:b] = sh_t
            tot_evals += ev_t

        g = data["M_iv"] @ delta_buf
        Q_out[s] = float(g @ (data["W_gmm"] @ g))
        iters_out[s] = tot_evals
    compute_ms = (time.perf_counter() - t0) * 1000.0
    sh_errs = np.abs(shares_first - data["s_obs"])
    max_sh_err = float("nan") if not np.all(np.isfinite(sh_errs)) else float(np.max(sh_errs))
    return {
        "Q": Q_out,
        "delta": delta_first,
        "shares": shares_first,
        "iters": iters_out,
        "compute_ms": compute_ms,
        "max_share_err": max_sh_err,
        "unconverged_markets": unconverged,
        "converged": unconverged == 0,
    }


def theta_to_pyblp_sigma_pi(th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map compact K=6 theta [const, hpwt, air, mpd, space, pi_{p/y}] to PyBLP (sigma, pi).

    Official PyBLP BLP (1995) tutorial X2 ordering: `1 + prices + hpwt + air + mpd + space`,
    with sigma_price = 0 fixed and pi_{price, 1/income} = th[5].
    """
    sigma = np.diag([th[0], 0.0, th[1], th[2], th[3], th[4]]).astype(np.float64)
    pi = np.array([[0.0], [th[5]], [0.0], [0.0], [0.0], [0.0]], dtype=np.float64)
    return sigma, pi


def run_pyblp_oracle(data_dir: pathlib.Path, thetas: np.ndarray) -> dict:
    """Run live official `pyblp` on the canonical BLP (1995) tutorial specification (incl. `space`)."""
    import pyblp

    pyblp.options.verbose = False
    product_data = pd.read_csv(data_dir / "blp_products.csv")
    agent_data = pd.read_csv(data_dir / "blp_agents.csv")
    product_formulations = (
        pyblp.Formulation("1 + hpwt + air + mpd + space"),
        pyblp.Formulation("1 + prices + hpwt + air + mpd + space"),
    )
    agent_formulation = pyblp.Formulation("0 + I(1 / income)")
    problem = pyblp.Problem(product_formulations, product_data, agent_formulation, agent_data)

    S = len(thetas)
    Q_pyblp = np.empty(S, dtype=np.float64)
    delta_first = None
    beta_first = None
    own_elast = None

    t0 = time.perf_counter()
    for s in range(S):
        sigma, pi = theta_to_pyblp_sigma_pi(thetas[s])
        # Optimization("return") evaluates the exact 1-step GMM objective, beta, Jacobian,
        # and SE at the fixed (sigma, pi) with zero outer optimization iterations.
        res = problem.solve(
            sigma=sigma,
            pi=pi,
            method="1s",
            optimization=pyblp.Optimization("return"),
            iteration=pyblp.Iteration("squarem", {"atol": 1e-14, "rtol": 0.0, "max_evaluations": 10000}),
            se_type="robust",
            finite_differences=False,
        )
        Q_pyblp[s] = float(res.objective)
        if s == 0:
            delta_first = res.delta[:, 0].copy()
            beta_first = res.beta[:, 0].copy()
            elast = res.compute_elasticities()
            own_list = []
            for m in sorted(product_data["market_ids"].unique()):
                mask = problem.products.market_ids[:, 0] == m
                jm = int(np.sum(mask))
                own_list.append(np.diag(elast[mask, :jm]))
            own_elast = np.concatenate(own_list)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "Q": Q_pyblp,
        "delta": delta_first,
        "beta": beta_first,
        "own_elast": own_elast,
        "compute_ms": wall_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_bin", type=pathlib.Path)
    parser.add_argument("--with-pyblp", action="store_true")
    parser.add_argument("--pyblp-limit", type=int, default=1, help="How many theta candidates to evaluate in pyblp")
    parser.add_argument("--out-npz", type=pathlib.Path, default=None)
    args = parser.parse_args()

    t_wall0 = time.perf_counter()
    data = read_blp_bin(args.input_bin)
    np_res = run_numpy_solver(data)
    np_wall_ms = (time.perf_counter() - t_wall0) * 1000.0

    report = {
        "S": int(data["S"]),
        "N": int(data["N"]),
        "T": int(data["T"]),
        "I": int(data["I"]),
        "numpy_compute_ms": np_res["compute_ms"],
        "numpy_wall_ms": np_wall_ms,
        "numpy_Q0": float(np_res["Q"][0]),
        "numpy_Q_min": float(np.min(np_res["Q"])),
        "numpy_total_evals": int(np.sum(np_res["iters"])),
        "numpy_max_share_err": np_res["max_share_err"],
        "numpy_converged": np_res["converged"],
        "numpy_unconverged_markets": np_res["unconverged_markets"],
    }

    if args.with_pyblp:
        py_res = run_pyblp_oracle(args.input_bin.parent, data["thetas"][: args.pyblp_limit])
        report["pyblp_compute_ms"] = py_res["compute_ms"]
        report["pyblp_limit"] = args.pyblp_limit
        report["pyblp_Q0"] = float(py_res["Q"][0])
        report["max_delta_diff_vs_pyblp"] = float(np.max(np.abs(np_res["delta"] - py_res["delta"])))
        report["max_Q_diff_vs_pyblp"] = float(
            np.max(np.abs(np_res["Q"][: args.pyblp_limit] - py_res["Q"]))
        )
        if args.out_npz:
            np.savez(
                args.out_npz,
                Q_numpy=np_res["Q"],
                delta_numpy=np_res["delta"],
                shares_numpy=np_res["shares"],
                iters_numpy=np_res["iters"],
                Q_pyblp=py_res["Q"],
                delta_pyblp=py_res["delta"],
                beta_pyblp=py_res["beta"],
                own_elast_pyblp=py_res["own_elast"],
            )
    elif args.out_npz:
        np.savez(
            args.out_npz,
            Q_numpy=np_res["Q"],
            delta_numpy=np_res["delta"],
            shares_numpy=np_res["shares"],
            iters_numpy=np_res["iters"],
        )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
