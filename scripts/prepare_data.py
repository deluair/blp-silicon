"""Prepare aligned binary inputs (`BLP1`) from the canonical BLP (1995) US Automobile CSVs.

Generates:
  - data/blp1995_single.bin   (S=1, canonical BLP 1995 published nonlinear parameter vector)
  - data/blp1995_sweep64.bin  (S=64, multi-sigma GMM objective sweep around BLP 1995)

All numbers derive strictly from primary-source `data/blp_products.csv` and `data/blp_agents.csv`.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct

import numpy as np
import pandas as pd

MAGIC = 0x0035393931504C42  # "BLP1995\0" little-endian

# Canonical BLP (1995) demand-only nonlinear parameters (PyBLP tutorial / Table IV):
# [sigma_const, sigma_price, sigma_hpwt, sigma_air, sigma_mpd, pi_{price, 1/income}]
THETA_PUBLISHED = np.array([3.612, 0.0, 4.628, 1.818, 1.050, -43.501], dtype=np.float64)


def _pad16(buf: bytearray) -> None:
    rem = len(buf) % 16
    if rem:
        buf.extend(b"\x00" * (16 - rem))


def build_candidate_grid_64() -> np.ndarray:
    """Deterministic 64-point multi-sigma GMM sweep anchored at THETA_PUBLISHED (index 0).

    Includes:
      - Index 0: exact canonical BLP (1995) published parameter vector
      - Indices 1..63: deterministic Halton-style / structured perturbations spanning
        sigma_const, sigma_price, sigma_hpwt, sigma_air, sigma_mpd, and pi_{p/y}
        to benchmark the exact BLP GMM outer-loop inner contraction bottleneck.
    """
    thetas = np.zeros((64, 6), dtype=np.float64)
    thetas[0] = THETA_PUBLISHED

    # 1..16: 1D profile sweep along pi_{price, 1/income} around -43.501
    pi_vals = np.linspace(-55.0, -30.0, 16)
    for idx, pv in enumerate(pi_vals, start=1):
        thetas[idx] = THETA_PUBLISHED.copy()
        thetas[idx, 5] = pv

    # 17..32: 1D profile sweep along sigma_const around 3.612
    sc_vals = np.linspace(1.0, 5.5, 16)
    for idx, sv in enumerate(sc_vals, start=17):
        thetas[idx] = THETA_PUBLISHED.copy()
        thetas[idx, 0] = sv

    # 33..48: Joint 2D grid of (sigma_price, sigma_hpwt)
    sp_grid = [0.0, 0.25, 0.50, 0.75]
    sh_grid = [2.5, 3.8, 4.628, 5.8]
    k = 33
    for sp in sp_grid:
        for sh in sh_grid:
            thetas[k] = THETA_PUBLISHED.copy()
            thetas[k, 1] = sp
            thetas[k, 2] = sh
            k += 1

    # 49..63: Deterministic multi-dimensional perturbations across all 6 parameters
    rng = np.random.default_rng(1995)
    for idx in range(49, 64):
        scale = rng.uniform(0.65, 1.35, size=6)
        cand = THETA_PUBLISHED * scale
        cand[1] = rng.uniform(0.0, 0.8)  # nonzero sigma_price
        thetas[idx] = cand

    return thetas


def load_blp1995_arrays(data_dir: pathlib.Path) -> dict[str, np.ndarray | int]:
    """Load canonical BLP (1995) CSVs and compute exact 1-step 2SLS/GMM projection matrices."""
    products = pd.read_csv(data_dir / "blp_products.csv")
    agents = pd.read_csv(data_dir / "blp_agents.csv")

    markets = sorted(products["market_ids"].unique())
    T = len(markets)
    assert T == 20, f"Expected 20 markets, got {T}"

    # Sort deterministically preserving within-market CSV order
    prod_frames = []
    agent_frames = []
    market_offsets = [0]
    for m in markets:
        pm = products[products["market_ids"] == m]
        am = agents[agents["market_ids"] == m]
        assert len(am) == 200, f"Expected 200 agents in market {m}, got {len(am)}"
        prod_frames.append(pm)
        agent_frames.append(am)
        market_offsets.append(market_offsets[-1] + len(pm))

    prod_df = pd.concat(prod_frames, ignore_index=True)
    N = len(prod_df)
    I = 200
    K = 6
    M = 13

    s_obs = prod_df["shares"].to_numpy(dtype=np.float64)
    log_s_obs = np.log(s_obs)

    # Standard logit initial guess delta_0 = ln(s_j) - ln(s_0t)
    delta_init = np.empty(N, dtype=np.float64)
    for t in range(T):
        a, b = market_offsets[t], market_offsets[t + 1]
        s0 = 1.0 - float(np.sum(s_obs[a:b]))
        delta_init[a:b] = log_s_obs[a:b] - np.log(s0)

    # X2 (N, 6): [1, prices, hpwt, air, mpd, prices]
    X2 = np.column_stack(
        [
            np.ones(N, dtype=np.float64),
            prod_df["prices"].to_numpy(dtype=np.float64),
            prod_df["hpwt"].to_numpy(dtype=np.float64),
            prod_df["air"].to_numpy(dtype=np.float64),
            prod_df["mpd"].to_numpy(dtype=np.float64),
            prod_df["prices"].to_numpy(dtype=np.float64),
        ]
    )

    # V (T, K, I): agent draws laid out with I contiguous for 128-bit NEON FMLA
    V = np.empty((T, K, I), dtype=np.float64)
    W_agents = np.empty((T, I), dtype=np.float64)
    for t, am in enumerate(agent_frames):
        V[t, 0, :] = am["nodes0"].to_numpy(dtype=np.float64)
        V[t, 1, :] = am["nodes1"].to_numpy(dtype=np.float64)
        V[t, 2, :] = am["nodes2"].to_numpy(dtype=np.float64)
        V[t, 3, :] = am["nodes3"].to_numpy(dtype=np.float64)
        V[t, 4, :] = am["nodes4"].to_numpy(dtype=np.float64)
        V[t, 5, :] = 1.0 / am["income"].to_numpy(dtype=np.float64)
        W_agents[t, :] = am["weights"].to_numpy(dtype=np.float64)

    # Linear characteristics X1 (N, 5) and demand instruments ZD (N, 13) matching PyBLP
    X1 = np.column_stack(
        [
            np.ones(N, dtype=np.float64),
            prod_df["hpwt"].to_numpy(dtype=np.float64),
            prod_df["air"].to_numpy(dtype=np.float64),
            prod_df["mpd"].to_numpy(dtype=np.float64),
            prod_df["space"].to_numpy(dtype=np.float64),
        ]
    )
    inst_cols = [f"demand_instruments{i}" for i in range(8)]
    ZD = np.column_stack([X1, prod_df[inst_cols].to_numpy(dtype=np.float64)])
    assert ZD.shape == (N, M)

    # PyBLP 1-step 2SLS weighting matrix W = (Z'Z / N)^{-1}
    W = np.linalg.inv((ZD.T @ ZD) / float(N))
    # Concentrated IV projection: beta = P_iv @ delta, xi = delta - X1 @ beta
    # g = (ZD' @ xi) / N = M_iv @ delta, Q = N * g' W g = g' (N * W) g
    A_iv = X1.T @ ZD @ W @ ZD.T @ X1
    P_iv = np.linalg.solve(A_iv, X1.T @ ZD @ W @ ZD.T)
    M_iv = (ZD.T - (ZD.T @ X1) @ P_iv) / float(N)
    W_gmm_scaled = float(N) * W

    return {
        "T": T,
        "N": N,
        "I": I,
        "K": K,
        "M": M,
        "market_offsets": np.array(market_offsets, dtype=np.uint64),
        "s_obs": np.ascontiguousarray(s_obs, dtype=np.float64),
        "log_s_obs": np.ascontiguousarray(log_s_obs, dtype=np.float64),
        "delta_init": np.ascontiguousarray(delta_init, dtype=np.float64),
        "X2": np.ascontiguousarray(X2, dtype=np.float64),
        "V": np.ascontiguousarray(V, dtype=np.float64),
        "W_agents": np.ascontiguousarray(W_agents, dtype=np.float64),
        "M_iv": np.ascontiguousarray(M_iv, dtype=np.float64),
        "W_gmm": np.ascontiguousarray(W_gmm_scaled, dtype=np.float64),
        "X1": X1,
        "ZD": ZD,
        "P_iv": P_iv,
        "W_raw": W,
    }


def write_blp_bin(
    out_path: pathlib.Path,
    arrays: dict,
    thetas: np.ndarray,
    max_iters: int = 2000,
    tol: float = 1e-13,
) -> dict:
    """Serialize aligned `BLP1` binary file consumed identically by ARM64 NEON and C."""
    thetas = np.ascontiguousarray(thetas, dtype=np.float64)
    S, K = thetas.shape
    assert K == arrays["K"]

    buf = bytearray()
    # 80-byte header (16-byte aligned)
    buf.extend(
        struct.pack(
            "<QQQQQQQQdQ",
            MAGIC,
            int(arrays["T"]),
            int(arrays["N"]),
            int(arrays["I"]),
            int(arrays["K"]),
            int(arrays["M"]),
            int(S),
            int(max_iters),
            float(tol),
            0,
        )
    )
    assert len(buf) == 80

    for key in ("market_offsets", "s_obs", "log_s_obs", "delta_init", "X2", "V", "W_agents", "M_iv", "W_gmm"):
        buf.extend(arrays[key].tobytes())
        _pad16(buf)

    buf.extend(thetas.tobytes())
    _pad16(buf)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(buf))
    return {
        "path": str(out_path),
        "bytes": len(buf),
        "S": S,
        "sha256": hashlib.sha256(buf).hexdigest(),
    }


def main() -> None:
    root = pathlib.Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    arrays = load_blp1995_arrays(data_dir)

    m_single = write_blp_bin(data_dir / "blp1995_single.bin", arrays, THETA_PUBLISHED[None, :])
    m_sweep = write_blp_bin(data_dir / "blp1995_sweep64.bin", arrays, build_candidate_grid_64())
    print(json.dumps({"single": m_single, "sweep64": m_sweep}, indent=2))


if __name__ == "__main__":
    main()
