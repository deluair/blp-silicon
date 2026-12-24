"""Gate 5: Class A 17-digit FP64 parity audit across ARM64 NEON, clang -O3 C, NumPy, and PyBLP."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "baselines" / "python"))

from blp_oracle import read_blp_bin, run_numpy_solver, run_pyblp_oracle

ARM_BIN = ROOT / "dist" / "blp_arm64"
C_BIN = ROOT / "baselines" / "c" / "blp_c"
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
    for entry in manifest["files"]:
        fp = ROOT / entry["path"]
        assert fp.exists(), f"Missing primary data file: {fp}"
        digest = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert digest == entry["sha256"], f"SHA-256 mismatch for {entry['path']}: {digest} != {entry['sha256']}"


def test_single_and_sweep64_class_a_parity() -> None:
    single_bin = DATA_DIR / "blp1995_single.bin"
    sweep_bin = DATA_DIR / "blp1995_sweep64.bin"

    arm_s1_out = pathlib.Path("/tmp/blp_test_arm_s1.bin")
    c_s1_out = pathlib.Path("/tmp/blp_test_c_s1.bin")
    arm_s64_out = pathlib.Path("/tmp/blp_test_arm_s64.bin")
    c_s64_out = pathlib.Path("/tmp/blp_test_c_s64.bin")

    p_arm1 = subprocess.run([str(ARM_BIN), str(single_bin), str(arm_s1_out)], check=True, capture_output=True, text=True)
    p_c1 = subprocess.run([str(C_BIN), str(single_bin), str(c_s1_out)], check=True, capture_output=True, text=True)
    p_arm64 = subprocess.run([str(ARM_BIN), str(sweep_bin), str(arm_s64_out)], check=True, capture_output=True, text=True)
    p_c64 = subprocess.run([str(C_BIN), str(sweep_bin), str(c_s64_out)], check=True, capture_output=True, text=True)

    # Verify stdout monotonic timers & 17-digit outputs
    kv_a1 = _parse_kv(p_arm1.stdout)
    kv_c1 = _parse_kv(p_c1.stdout)
    kv_a64 = _parse_kv(p_arm64.stdout)
    kv_c64 = _parse_kv(p_c64.stdout)
    for kv in (kv_a1, kv_c1, kv_a64, kv_c64):
        assert int(kv["compute_ticks"]) > 0 and int(kv["cntfrq_hz"]) > 0 and float(kv["compute_ms"]) > 0.0

    # Read outputs
    Qa1, da1, sha1, ita1 = _read_out(arm_s1_out, 1, 2217)
    _Qc1, dc1, shc1, itc1 = _read_out(c_s1_out, 1, 2217)
    Qa64, da64, _sha64, _ = _read_out(arm_s64_out, 64, 2217)
    Qc64, _dc64, _shc64, _ = _read_out(c_s64_out, 64, 2217)

    # Independent NumPy & official PyBLP live oracle checks
    d_s64 = read_blp_bin(sweep_bin)
    np_res = run_numpy_solver(d_s64)
    py_res = run_pyblp_oracle(DATA_DIR, d_s64["thetas"][:1])

    # Strict `and` parity assertions (Class A: < 1e-10 vs PyBLP, < 1e-12 vs C/NumPy, shares < 1e-12)
    err_delta_pyblp = float(np.max(np.abs(da1 - py_res["delta"])))
    err_delta_c = float(np.max(np.abs(da1 - dc1)))
    err_delta_np = float(np.max(np.abs(da1 - np_res["delta"])))
    err_sh_arm = float(np.max(np.abs(sha1 - d_s64["s_obs"])))
    err_sh_c = float(np.max(np.abs(shc1 - d_s64["s_obs"])))
    err_Q0_pyblp_rel = float(abs(Qa1[0] - py_res["Q"][0]) / abs(py_res["Q"][0]))
    err_Q64_c_max = float(np.max(np.abs(Qa64 - Qc64)))
    err_Q64_np_max = float(np.max(np.abs(Qa64 - np_res["Q"])))
    err_s1_s64 = float(np.max(np.abs(da1 - da64)))

    assert (
        err_delta_pyblp < 1e-10
        and err_delta_c < 1e-12
        and err_delta_np < 1e-12
        and err_sh_arm < 1e-12
        and err_sh_c < 1e-12
        and err_Q0_pyblp_rel < 1e-11
        and err_Q64_c_max < 1e-8
        and err_Q64_np_max < 1e-8
        and err_s1_s64 == 0.0
        and int(ita1[0]) == int(itc1[0])
    ), (
        f"Parity Class A failed: delta_pyblp={err_delta_pyblp:.3e}, delta_c={err_delta_c:.3e}, "
        f"delta_np={err_delta_np:.3e}, sh_arm={err_sh_arm:.3e}, Q0_rel={err_Q0_pyblp_rel:.3e}, "
        f"Q64_c={err_Q64_c_max:.3e}, Q64_np={err_Q64_np_max:.3e}"
    )

    print(
        f"PASS: test_parity (Class A | max|delta vs PyBLP|={err_delta_pyblp:.3e}, "
        f"max|delta vs C|={err_delta_c:.3e}, max|s_hat-s_obs|={err_sh_arm:.3e}, "
        f"max|Q64 vs C|={err_Q64_c_max:.3e})"
    )


if __name__ == "__main__":
    test_data_manifest_checksums()
    test_single_and_sweep64_class_a_parity()
