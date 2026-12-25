![BLP-Silicon Header](assets/header.jpg)

# `blp-silicon`

**Berry-Levinsohn-Pakes (1995) Random-Coefficients Logit Market-Share Inversion (Contraction Mapping + Varadhan-Roland SQUAREM-3 + Concentrated GMM Sweep) in Raw ARM64 NEON Machine Code.**

Zero compiler (`clang`), zero assembler (`as`), zero linker (`ld`), and zero imported `libc`/`libm` symbols (`nm -u` empty; the Mach-O carries only the standard `LC_LOAD_DYLINKER` / `libSystem.B.dylib` load command required by Apple Silicon `dyld`, making zero calls into it). A pure-stdlib Python emitter ([`silicon/build_blp.py`](silicon/build_blp.py)) writes raw 32-bit AArch64 + 128-bit NEON FP64 machine-code words, direct XNU BSD syscalls (`svc #0x80`), overflow-checked input bounds validation, NaN-safe convergence and formatting logic, and an inline SHA-256 `LC_CODE_SIGNATURE` directly into a **16,630-byte** standalone macOS Apple Silicon executable ([`dist/blp_arm64`](dist/blp_arm64)).

Evaluated on the full canonical **Berry, Levinsohn & Pakes (1995) US Automobile** dataset matching the official PyBLP tutorial specification (including the `space` random coefficient; 20 markets, 1971–1990, 2,217 model-years, 200 importance-sampled agents per market):

- **Parity Class A (dynamically verified FP64):** `max |delta_arm64 - delta_pyblp| = 6.82e-13` across all 2,217 model-years; `max rel |Q_arm64 - Q_pyblp| = 6.27e-13` across 8 diverse multi-coefficient candidates; `max |delta_arm64 - delta_c_simd| = 4.00e-15`; `max |s_hat - s_obs| = 3.30e-16` (~1.5× FP64 machine epsilon `2.22e-16`); `unconverged_markets = 0`.
- **Throughput (Apple M5, 64 distinct candidates, 58,994 contractions):** **253.3 ms** compute-only (**232.9k contractions/s**, **252.6 full 20-market inversions/s**) — **matching and edging out** an equally-vectorized hand-written NEON-intrinsics C implementation (**257.6 ms**, **1.02×**), **2.67× faster** than strict-IEEE vector-libm C (`clang -O3 -mcpu=native -fveclib=Darwin_libsystem_m`, **677.2 ms**), **2.73× faster** than strict-IEEE scalar-libm C (`clang -O3 -mcpu=native`, **692.6 ms**), **2.93× faster** than vectorized Python NumPy on Apple Accelerate (**741.8 ms**), and **19.7× faster** than official `PyBLP 1.3.0` contraction-only (`compute_delta`, extrapolated from 3-trial warmed `S = 8` medians).

![BLP-Silicon Benchmark & Convergence](assets/blp_benchmark.png)

---

## Primary-Source Dataset & Canonical Specification

All benchmarks and parity checks run exclusively on the real primary-source **BLP (1995) US Automobile** dataset from the official `jeffgortmaker/pyblp` repository (pinned with LF line endings via [`.gitattributes`](.gitattributes) and verified against [`data/manifest.json`](data/manifest.json) before every build):

| File | Rows / Size | Scope | SHA-256 |
| :--- | ---: | :--- | :--- |
| [`data/blp_products.csv`](data/blp_products.csv) | 2,217 rows | 20 US auto markets (1971–1990), $J_t \in [72, 150]$ model-years/market | `d203985e5caf6fbcf518ef4ca81748b06f749a3822277dddf8e77bc004859a01` |
| [`data/blp_agents.csv`](data/blp_agents.csv) | 4,000 rows | 200 importance-sampled agents/market (Pakes-Pollard weight sum `0.15407041`) | `40d0c6c0fcdaf6ae2b238f89d4ae7674f9419c81191908bd5c0cf86605a05cc8` |
| [`data/blp1995_single.bin`](data/blp1995_single.bin) | 615,888 B | Aligned `BLP1` binary ($S = 1$, canonical BLP 1995 published vector) | `ce3141451cfe34a050cbdefa10e812adb4edc6748a1298fe26f569ecf46f52bf` |
| [`data/blp1995_sweep64.bin`](data/blp1995_sweep64.bin) | 618,912 B | Aligned `BLP1` binary ($S = 64$ strictly distinct sweep candidates) | `0537d21c349feab663f05aab38f84aec5e7a973e88c32eaf15677a1cd7681d63` |

**Official PyBLP BLP (1995) Automobile Tutorial Demand Specification:**
- Linear characteristics $X_1$: `1 + hpwt + air + mpd + space` ($K_1 = 5$).
- Demand instruments $Z_D$: $X_1$ plus `demand_instruments0..7` ($M_D = 13$), 1-step 2SLS weighting matrix $W = (Z_D' Z_D / N)^{-1}$.
- Nonlinear characteristics $X_2$: `1 + prices + hpwt + air + mpd + space` ($K_2 = 6$), with published diagonal random coefficients $\sigma = \operatorname{diag}(3.612,\; 0.0,\; 4.628,\; 1.818,\; 1.050,\; 2.056)$ paired with `nodes0..nodes4` (skipping fixed zero $\sigma_{\text{price}} = 0$) and demographic price-income interaction $\pi_{p, 1/\text{income}} = -43.501$ on `prices × (1 / income)`.
- In the solver's compact $K = 6$ representation (omitting the identically-zero $\sigma_{\text{price}}$ column without changing $\mu_{ji}$), $X_{2,\text{compact}} = [1, \text{hpwt}, \text{air}, \text{mpd}, \text{space}, \text{prices}]$, $V_{\text{compact}} = [\text{nodes0}, \dots, \text{nodes4}, 1/\text{income}]$, and $\theta^{(0)} = [3.612,\; 4.628,\; 1.818,\; 1.050,\; 2.056,\; -43.501]$.
- At $\theta^{(0)}$, the canonical specification recovers exact BLP (1995) 1-step GMM objective $Q(\theta^{(0)}) = 776.617097005$ and own-price elasticities across all 2,217 model-years: **min `-6.82`**, **median `-4.07`**, **mean `-3.92`**, **max `-1.54`**.
- On the largest market (1988, $J = 150$), Varadhan-Roland (2008) SQUAREM-3 reaches `tol = 1e-13` in **40 contraction evaluations** vs **218 evaluations** for plain BLP contraction (**5.45× fewer evaluations**).

---

## Benchmark Results (Apple M5, `arm64`, macOS)

All timings are medians over warmed trials (`scripts/benchmark.py`, full raw JSON in [`data/benchmark_results.json`](data/benchmark_results.json)). Every native binary consumes the identical zero-copy `BLP1` file, enforces identical bounds/NaN/convergence guards, and measures compute-only latency internally via monotonic `isb; mrs cntvct_el0 / cntfrq_el0`.

### 1. Single 20-Market × 2,217-Model-Year × 200-Agent Solve (`S = 1`)

| Engine | Compute-Only (ms) | End-to-End Wall (ms) | Evals | Speedup vs Compute | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Raw ARM64 NEON (`dist/blp_arm64`)** | **3.83** | **5.79** | 873 | **1.00×** | 16,630 B binary, 445 NEON ops, 0 symbol imports |
| NEON-Intrinsics C (`baselines/c/blp_c_simd`) | 3.91 | 5.84 | 873 | 1.02× slower | `<arm_neon.h>`, matched 4-row blocking + inline `exp` |
| Scalar-libm C (`baselines/c/blp_c`) | 10.13 | 12.02 | 872 | 2.65× slower | `clang -O3 -mcpu=native`, strict IEEE, scalar `_exp`/`_log` |
| Vector-libm C (`baselines/c/blp_c_veclib`) | 10.24 | 12.12 | 873 | 2.67× slower | `clang -O3 -mcpu=native -fveclib=Darwin_libsystem_m` (`_simd_exp_d2`) |
| Python NumPy (Apple Accelerate AMX) | 11.17 | — | 873 | 2.92× slower | Matched SQUAREM-3 (`x @ A`, `A @ r`, `np.exp`) |
| Official `PyBLP 1.3.0` (`compute_delta`) | 78.91 | — | — | 20.61× slower | Pure 20-market contraction (incl. `ProblemMarket` init) |
| Official `PyBLP 1.3.0` (`Optimization("return")`) | 1,144.16 | — | — | 298.85× slower | Single fixed-parameter 1-step eval (incl. Jacobian & SE; no outer opt.) |

### 2. 64-Candidate Multi-Sigma BLP GMM Objective Sweep (`S = 64` Distinct Candidates)

Workload: 28,377,600 precomputed `A`-matrix `exp` evaluations (`2,217 × 200 × 64`) plus ~59,000 contraction evaluations (~6.6M additional `exp(delta - d_shift)` calls and ~2.6B fused multiply-adds).

| Engine | Compute-Only (ms) | Wall-Clock (ms) | Evals | Contractions / sec | Inversions / sec | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw ARM64 NEON (`dist/blp_arm64`)** | **253.32** | **255.81** | 58,994 | **232,882** | **252.6** | **1.00×** |
| NEON-Intrinsics C (`baselines/c/blp_c_simd`) | 257.59 | 260.58 | 58,992 | 229,019 | 248.5 | 1.02× slower |
| Vector-libm C (`-fveclib=Darwin_libsystem_m`) | 677.21 | 681.26 | 59,001 | 87,124 | 94.5 | 2.67× slower |
| Scalar-libm C (`clang -O3 -mcpu=native`) | 692.55 | 695.44 | 58,992 | 85,180 | 92.4 | 2.73× slower |
| Python NumPy (Apple Accelerate AMX) | 741.76 | — | 58,994 | 79,532 | 86.3 | 2.93× slower |
| Official `PyBLP 1.3.0` (`compute_delta`, 8× est.) | 4,979.43* | — | — | — | 12.9 | 19.66× slower* |

*\*PyBLP `S = 64` time is linearly extrapolated (`8×`) from the warmed 3-trial median on the first 8 diverse multi-coefficient candidates (`622.43 ms` for `S = 8` → `8 / 0.62243 s = 12.85 inv/s`, identically `64 / 4.97943 s`).*

**What the four-way C breakdown proves:**
1. **Register-blocked NEON `FMLA.2D` reassociation dominates:** Switching portable C from scalar `_exp` (`692.6 ms`) to Apple's strict-IEEE vector `_simd_exp_d2` via `-fveclib=Darwin_libsystem_m` (`677.2 ms`) recovers only ~2.2% of total wall time on Apple M5 because `A`-matrix exponentiation is a small fraction of the sweep compared to the ~59,000 `D += A^T x` and `phi = A r` passes. Without explicit SIMD reassociation, strict IEEE-754 C must preserve left-to-right summation order on `phi += Aj[i] * D[i]`.
2. **Zero-compiler raw ARM64 matches hand-written NEON-intrinsics C:** Giving `clang` the exact same 4-row register-blocked `vfmaq_f64` reduction tree and inline Cody-Waite `exp` via `<arm_neon.h>` (`baselines/c/blp_c_simd.c`) closes the gap to **257.6 ms** — within **1.7%** of our 16.6 KB zero-compiler binary (**253.3 ms**), with the small remaining edge coming from pinning all 18 `exp` constants permanently in `v14..v31` and inlining `_log_d` with zero PLT/dyld stub overhead.

---

## Numerical Parity & Safety Audit (Parity Class A)

Verified by [`tests/test_parity.py`](tests/test_parity.py) against live `PyBLP 1.3.0` (on **all 8 diverse multi-coefficient candidates** `thetas[0..7]`), all three C baselines, and independent NumPy; `parity_class` is computed dynamically from measured errors (`scripts/benchmark.py`):

| Comparison | Quantity | Max Abs Error | Max Rel Error | Parity Class |
| :--- | :--- | ---: | ---: | :---: |
| `blp_arm64` vs `PyBLP 1.3.0` | Mean utilities $\delta_j$ ($N = 2{,}217$) | `6.82e-13` | `1.64e-10` | **A** |
| `blp_arm64` vs `PyBLP 1.3.0` | 1-step GMM $Q(\theta)$ (all 8 diverse candidates) | `5.22e-10` | `6.27e-13` | **A** |
| `blp_arm64` vs `NEON-Intrinsics C` | Mean utilities $\delta_j$ ($N = 2{,}217$) | `4.00e-15` | — | **A** |
| `blp_arm64` vs `Vector-libm C` | Mean utilities $\delta_j$ ($N = 2{,}217$) | `7.11e-15` | — | **A** |
| `blp_arm64` vs `Scalar-libm C` | Mean utilities $\delta_j$ ($N = 2{,}217$) | `2.04e-14` | — | **A** |
| `blp_arm64` vs `NumPy` | Mean utilities $\delta_j$ ($N = 2{,}217$) | `4.88e-15` | — | **A** |
| `blp_arm64` vs observed $s_j^{\text{obs}}$ | Implied shares $\hat{s}_j$ ($N = 2{,}217$) | `3.30e-16` | — | **A** |
| `blp_arm64` vs `Scalar-libm C` | 1-step GMM $Q(\theta)$ (all 64 candidates) | `9.63e-11` | `1.15e-13` | **A** |
| `blp_arm64` vs `NEON-Intrinsics C` | 1-step GMM $Q(\theta)$ (all 64 candidates) | `9.47e-11` | — | **A** |

- **Iteration telemetry (`S = 64`):** `58,994` evaluations in `blp_arm64` and `NumPy`, `58,992` in `blp_c_simd` and `blp_c` (max per-candidate difference `3` evaluations due to FP reduction order near `tol = 1e-13`), `59,001` in `blp_c_veclib`.
- **Standalone math precision (`tests/test_parity.py` vs 50-digit `Decimal`):** Cody-Waite + degree-12 Horner `exp` achieves **`3.43e-16`** max relative error across `[-500, 500]` (including `3.41e-16` at the worst-case half-`ln 2` boundary `x = -0.3465714622799726`), preserves `NaN`, and underflows `x < -708.0` cleanly to `0.0`. The IEEE-754 mantissa-reduction + degree-9 hyperbolic-series `log` achieves **`1.06e-16`** max relative error over `[1e-200, 1e200]` with explicit guards for `NaN`, `< 0` (`qNaN`), `±0` (`-Inf`), `+Inf`, and positive subnormals.
- **Bounds, NaN, and non-convergence safety (`tests/test_parity.py`):** All 4 native binaries are tested (with `timeout=5`) against 11 malformed inputs (truncated header/payload, `T=0`, `N=0`, `I<8`, `I%8!=0`, non-monotonic/bad-terminal offsets, 64-bit dimension overflow, NaN/negative `tol`), `NaN`/`+Inf` utility inputs (guaranteed termination, prints `nan`, emits `converged=0`), and `max_iters=1` non-convergence (explicit `converged=0 unconverged_markets>0`).

---

## Verified ARM64 + NEON Disassembly (`otool -tvj dist/blp_arm64`)

Binary hygiene summary: **16,630 bytes** total (`7,712` B `__TEXT.__text` = **1,928 instructions**; `715` B `__TEXT.__const`), **445 128-bit NEON / `Q` instructions** (`114` `fmla.2d`, `78` `mov.16b`, `44` `ldp q`, `42` `ldr q`, `20` `fmul.2d`, `18` `stp q`, `17` `movi.2d`, `14` `dup.2d`, `12` `fmls.2d`, `10` `fmax.2d`, `9` `fsub.2d`, `8` `fadd.2d`, `8` `faddp.2d`, `6` each of `fcmgt.2d`/`fmin.2d`/`frintn.2d`/`fcvtns.2d`/`add.2d`/`shl.2d`/`bic.16b`, `4` `fdiv.2d`, `3` `str q`, `2` `fneg.2d`), `nm -u` empty, `codesign -vvv` valid, full-binary reg-31 audit clean (zero `mov x*, xzr`).

| Address | Hex Word | ARM64 / NEON Instruction | Kernel Role |
| :--- | :--- | :--- | :--- |
| `0x1000017a8` | `d5033fdf` | `isb` | Serialize hardware monotonic timer |
| `0x1000017ac` | `d53be040` | `mrs x0, CNTVCT_EL0` | Start compute-only cycle counter |
| `0x100001b48` | `ad400560` | `ldp q0, q1, [x11]` | Load 4× FP64 $\mu_{ji}$ values |
| `0x100001b50` | `4ee2d400` | `fsub.2d v0, v0, v2` | Shift $\mu_{ji} - c_i$ for overflow safety |
| `0x100001b58` | `6ee0e60a` | `fcmgt.2d v10, v16, v0` | Detect true underflow ($x < -708$, false on NaN) |
| `0x100001b60` | `4e70f400` | `fmax.2d v0, v0, v16` | NaN-propagating lower clamp for `exp` |
| `0x100001b78` | `4e618842` | `frintn.2d v2, v2` | Round $k = \text{round}(x / \ln 2)$ |
| `0x100001b80` | `4e61a844` | `fcvtns.2d v4, v2` | Convert $k$ to signed `int64x2` |
| `0x100001b88` | `4ef3cc40` | `fmls.2d v0, v2, v19` | Cody-Waite high reduction $x - k \cdot \ln 2_{\text{hi}}$ |
| `0x100001c60` | `4eee8484` | `add.2d v4, v4, v14` | Add IEEE-754 exponent bias (`+1023`) |
| `0x100001c68` | `4f745484` | `shl.2d v4, v4, #0x34` | Shift into exponent bits ($2^k$) |
| `0x100001c70` | `6e64dcc0` | `fmul.2d v0, v6, v4` | Reconstruct $2^k \cdot p(r)$ |
| `0x100001c78` | `4e6a1c00` | `bic.16b v0, v0, v10` | Zero underflow lanes while preserving NaN |
| `0x1000027f4` | `acc14490` | `ldp q16, q17, [x4], #0x20` | Load 4× FP64 agent weights $r_i = w_i / D_i$ |
| `0x1000027fc` | `4e70ce40` | `fmla.2d v0, v18, v16` | Accumulate $\phi_j$ (row $j$ of 4-row block) |
| `0x100002808` | `4e70ce82` | `fmla.2d v2, v20, v16` | Accumulate $\phi_{j+1}$ reusing `v16` |
| `0x100002814` | `4e70cec4` | `fmla.2d v4, v22, v16` | Accumulate $\phi_{j+2}$ reusing `v16` |
| `0x100002820` | `4e70cf06` | `fmla.2d v6, v24, v16` | Accumulate $\phi_{j+3}$ reusing `v16` |
| `0x100002834` | `7e70d810` | `faddp.2d d16, v0` | Horizontal NEON lane reduction $\to \phi_j$ |
| `0x100001018` | `d4001001` | `svc #0x80` | Direct XNU kernel syscall (zero `libc` calls) |

---

## Reproduction

```bash
# 1. Run all 6 verification gates (pinned manifest check before build, bit-exact ARM64
#    reproducibility vs committed binary, all 3 C baselines, binary hygiene/codesign/reg-31,
#    8-cand PyBLP Class A parity + standalone exp/log + malformed/NaN tests, ruff lint)
./scripts/verify.sh

# 2. Run standalone raw ARM64 NEON binary directly (zero Python/libc needed)
./dist/blp_arm64 data/blp1995_single.bin /tmp/out_single.bin
./dist/blp_arm64 data/blp1995_sweep64.bin /tmp/out_sweep64.bin

# 3. Re-run full 6-engine benchmark & regenerate benchmark figure
uv run --python 3.12 --with pyblp --with numpy --with pandas python scripts/benchmark.py
uv run --python 3.12 --with numpy --with matplotlib python scripts/make_chart.py
```

---

## Scope, Limitations & Honest Caveats

1. **Platform lock-in:** `dist/blp_arm64` emits raw macOS Apple Silicon (`arm64`) Mach-O executables with XNU BSD syscalls (`svc #0x80`) and the standard `LC_LOAD_DYLINKER` / `libSystem.B.dylib` load command required by `dyld` (though `nm -u` is empty and zero `libc`/`libm` functions are called). Porting to Linux ARM64 requires replacing the Mach-O header with ELF and Linux syscall numbers.
2. **Inner loop only (no full outer optimizer or supply side):** `blp_arm64` evaluates the BLP inner market-share contraction (SQUAREM-3) and concentrated 1-step GMM objective $Q(\theta)$ across candidate sweeps. It does not replace `PyBLP`'s full feature surface: outer quasi-Newton optimization (`L-BFGS-B`), analytic GMM gradients/Hessians, 2-step optimal weighting updates, micro-moments, nested logit ($\rho$), or Bertrand-Nash supply-side counterfactuals. Note also that the `PyBLP` `Optimization("return")` timing row measures a single fixed-parameter 1-step evaluation (including analytic Jacobian and robust SE), not an outer optimization loop, and `PyBLP`'s `S = 64` contraction figure is extrapolated linearly (`8×`) from warmed 3-trial `S = 8` medians.
3. **Single-core execution & `I % 8 == 0` alignment:** The binary executes single-threaded on one Apple Silicon performance core and strictly enforces $I \ge 8$ and $I \bmod 8 = 0$ (exact for BLP 1995's $I = 200$; non-multiples of 8 are rejected with exit code `3` and require zero-weight padding).
4. **Numerical domain of separated utility shifts:** Precomputing $A_{ji} = \exp(\mu_{ji} - c_i)$ and $b_i = \exp(-c_i)$ separately from $x_j = \exp(\delta_j - d_{\text{shift}})$ is exact across economically plausible utilities ($|\mu|, |\delta| \ll 700$), avoiding overflow while allowing `A` to be reused across all contraction steps. Under extreme synthetic cancellation (e.g., $\mu = 800, \delta = -900$), both $\exp(-c_i)$ and $\exp(\delta_j)$ underflow to `0.0` in FP64 separated-shift form; `blp_arm64` now propagates `NaN` cleanly and reports `converged=0` rather than returning a spurious finite probability.
5. **Re-association & convergence telemetry:** Like `baselines/c/blp_c_simd.c`, `dist/blp_arm64` uses 4-row / 2-lane NEON reduction trees rather than strict left-to-right scalar accumulation, which can shift total SQUAREM evaluation counts by a few steps across a 1,280-market sweep (`58,994` vs `58,992` in scalar C) while maintaining `< 2.1e-14` parity on $\delta_j$ and `< 1.2e-13` relative parity on $Q(\theta)$. Any market that exhausts `max_iters` or hits non-finite values increments `unconverged_markets` and emits `converged=0` on stdout; the SQUAREM-3 safeguard checks finite `diff_new` and $|\delta_{\text{new},j}| < 100$ rather than strict single-step monotonicity (matching standard Varadhan-Roland SQUAREM-3).
6. **Clean-checkout `.bin` reproducibility across BLAS builds:** Primary CSV hashes are invariant across platforms (enforced via `.gitattributes` `eol=lf`). Regenerating `.bin` files on a different BLAS/LAPACK stack can change the lowest bits of `M_iv` and `W_gmm` (e.g., `~1e-14` / `~1e-9` from matrix inversion order), which would alter `.bin` SHA-256 checksums without affecting Class A parity; `scripts/verify.sh` therefore verifies the committed manifest checksums directly before building.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (blp-silicon):** **No for general production (`1.02×`, statistical tie vs matched NEON-C / LLVM) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Matched 4-row blocking + inline NEON exp ties within 2% (3.83 vs 3.91 ms); 20.6×–299× vs PyBLP comes from leaving Python + algorithmic SQUAREM + NEON exp. Virtually all of the speedup over scalar C (`2.65×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `16,630 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`BLP 20-market SQUAREM contraction (2,217 obs)`) | **`3.83 ms`** (`1.00×`) | `3.91 ms` (**`1.02×`**) | `10.13 ms` (`2.65×`) | 78.91 ms (PyBLP) (`20.6×` vs PyBLP 1.3.0 (299× full eval)) |
| **Binary Footprint & Imports** | **`16,630 B`**, `445` NEON/Q ops, **`0` libc/libm imports** | `34,120 B` (`clang`/LLVM; same backend as `rustc`) | ~`34–51 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

### Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

Live symmetric audit and interleaved median benchmark on **Apple M5 Max** (`Apple clang 21.0.0`, strict IEEE-754 `-O3 -mcpu=native`, internal `CNTVCT_EL0 @ 24 MHz`, `scripts/verify.sh` 6/6 PASS):

| Field | Value |
| :--- | :--- |
| **`arm64_ms`** | **`3.6017 ms`** (`S=1`, 31 interleaved trials, IQR `[3.5851, 3.6249] ms`, 873 evals) · **`236.5910 ms`** (`S=64`, 15 interleaved trials, IQR `[236.2634, 236.8820] ms`, 58,994 evals) |
| **`fair_c_ms`** | **`3.6429 ms`** (`S=1`, IQR `[3.6109, 3.6769] ms`, 873 evals) · **`238.3350 ms`** (`S=64`, IQR `[237.2025, 238.7425] ms`, 58,992 evals) |
| **`live_ratio`** (`fair_c_ms / arm64_ms`) | **`1.011×`** (`1.0114×` on `S=1`) · **`1.007×`** (`1.0074×` on `S=64`) |
| **`prior_ratio`** | `1.020×` (`3.91 / 3.83 ms` on `S=1`, Apple M5) · `1.017×` (`257.59 / 253.32 ms` on `S=64`) |
| **`handicap_fixed`** | **Symmetric:** (a) ARM64 (`silicon/build_blp.py`): replaced all `17× eor.16b v,v,v` non-zeroing stalls (8 in hot `_cs_phi_4row_loop`) with zero-cycle `movi.2d v, #0` (`-1.6%` `S=1`, `-1.85%` `S=64`); (b) NEON-C (`baselines/c/blp_c_simd.c`): added `__attribute__((always_inline))` on `neon_exp_f64x2` to eliminate 14.2M out-of-line `bl _neon_exp_f64x2` calls and constant reloads in `main()`'s `A`-matrix `exp` loop (`-2.6%` `S=1`, `-3.2%` `S=64`) |
| **`c_ffast_math_check`** | **CLEAN** — `clang -O3 -mcpu=native -Wall -Wextra -Werror -lm`, `restrict` on all `blp_contract_step_simd` pointers, zero `-ffast-math`/`-Ofast`/unsafe-math flags across repo |
| **`fp64_parity`** | **Class A PASS** (`max \|delta_arm64 - delta_fair_c\| = 4.00e-15`, `S=1 max \|dQ\| = 2.27e-13`, `S=64 max \|dQ\| = 9.47e-11`, `max \|s_hat - s_obs\| = 3.30e-16`, `unconverged_markets = 0`; 8-cand `PyBLP 1.3.0` `max \|d_delta\| = 3.96e-13`, `max rel \|dQ\| = 6.27e-13`) |
| **`verdict`** | **TIE (`1.011×` `S=1` / `1.007×` `S=64`)** — statistical dead heat within ~1% vs matched strict-IEEE NEON-C on Apple M5 Max; Rust/C with explicit NEON intrinsics remains the pragmatic production choice |

---

## Citations

- Berry, S., Levinsohn, J., & Pakes, A. (1995). *Automobile Prices in Market Equilibrium*. **Econometrica**, 63(4), 841–890.
- Conlon, C., & Gortmaker, J. (2020). *Best Practices for Differentiated Products Demand Estimation with PyBLP*. **The RAND Journal of Economics**, 51(4), 1108–1161.
- Varadhan, R., & Roland, C. (2008). *Simple and Globally Convergent Methods for Accelerating the Convergence of Any EM Algorithm*. **Scandinavian Journal of Statistics**, 35(2), 335–353.
