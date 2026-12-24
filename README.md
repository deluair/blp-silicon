![BLP-Silicon Header](assets/header.jpg)

# `blp-silicon`

**Berry-Levinsohn-Pakes (1995) Random-Coefficients Logit Market-Share Inversion (Contraction Mapping + Varadhan-Roland SQUAREM-3 + Concentrated GMM Sweep) in Raw ARM64 NEON Machine Code.**

Zero compiler (`clang`), zero assembler (`as`), zero linker (`ld`), zero `libc`, zero `libm`, zero external runtime symbols. A pure-stdlib Python emitter ([`silicon/build_blp.py`](silicon/build_blp.py)) writes raw 32-bit AArch64 + 128-bit NEON FP64 machine-code words, direct XNU BSD syscalls (`svc #0x80`), and an inline SHA-256 `LC_CODE_SIGNATURE` directly into a **16,630-byte** standalone macOS Apple Silicon executable ([`dist/blp_arm64`](dist/blp_arm64)).

Evaluated on the canonical **Berry, Levinsohn & Pakes (1995) US Automobile** dataset (20 markets, 1971–1990, 2,217 car models, 200 importance-sampled agents per market):

- **Parity Class A (17-digit IEEE-754 FP64):** `max |delta_arm64 - delta_pyblp| = 8.90e-13` across all 2,217 car models; `max |delta_arm64 - delta_c| = 1.02e-14`; `max |s_hat - s_obs| = 7.44e-16` (machine epsilon).
- **Throughput (Apple M4, 64-candidate GMM inner-loop sweep, 62,157 contractions):** **308.1 ms** compute-only (**201.7k contractions/s**, **207.7 full 20-market inversions/s**) — **2.83× faster** than matched strict-IEEE-754 `clang -O3 -mcpu=native` C (**871.6 ms**), **2.72× faster** than vectorized Python NumPy on Apple Accelerate (**837.3 ms**), and **20.8×–23.1× faster** than official `PyBLP` contraction-only (`compute_delta`).

![BLP-Silicon Benchmark & Convergence](assets/blp_benchmark.png)

---

## Primary-Source Dataset & Specification

All benchmarks and parity checks run exclusively on the real primary-source **BLP (1995) US Automobile** dataset downloaded directly from the official `jeffgortmaker/pyblp` repository (see [`data/manifest.json`](data/manifest.json)):

| File | Rows | Scope | SHA-256 |
| :--- | ---: | :--- | :--- |
| [`data/blp_products.csv`](data/blp_products.csv) | 2,217 | 20 US auto markets (1971–1990), $J_t \in [72, 150]$ models/market | `d203985e5caf6fbcf518ef4ca81748b06f749a3822277dddf8e77bc004859a01` |
| [`data/blp_agents.csv`](data/blp_agents.csv) | 4,000 | 200 importance-sampled agents/market (Pakes-Pollard weight sum `0.15407041`) | `40d0c6c0fcdaf6ae2b238f89d4ae7674f9419c81191908bd5c0cf86605a05cc8` |

**Canonical BLP (1995) Demand Specification (Table IV / PyBLP Tutorial):**
- Linear characteristics $X_1$: `1, hpwt, air, mpd, space` ($K_1 = 5$).
- Demand instruments $Z_D$: $X_1$ plus `demand_instruments0..7` ($M_D = 13$), 1-step 2SLS weighting matrix $W = (Z_D' Z_D / N)^{-1}$.
- Nonlinear utility $\mu_{ji}(\theta) = \sum_{k=0}^{5} \theta_k X_{2,j,k} V_{t,k,i}$ unifying diagonal random coefficients $\sigma$ on `[1, prices, hpwt, air, mpd]` and demographic price-income interaction $\pi_{p, 1/\text{income}}$ on `prices × (1 / income)`.
- Published anchor vector $\theta^{(0)} = [3.612,\; 0.0,\; 4.628,\; 1.818,\; 1.050,\; -43.501]$ recovers canonical BLP (1995) own-price elasticities across all 2,217 car models: **min `-5.67`**, **median `-3.97`**, **mean `-3.87`**, **max `-1.72`**.
- On the largest market (1988, $J = 150$), Varadhan-Roland (2008) SQUAREM-3 reaches `tol = 1e-13` in **45 contraction evaluations** vs **253 evaluations** for plain BLP contraction (**5.62× fewer evaluations**).

---

## Benchmark Results (Apple M4, `arm64`, macOS)

All timings are medians over warmed trials (`scripts/benchmark.py`, full raw JSON in [`data/benchmark_results.json`](data/benchmark_results.json)). Native binaries (`dist/blp_arm64` and `baselines/c/blp_c`) run the **exact same algorithm**, stabilization, SQUAREM-3 safeguards, and zero-copy `BLP1` binary format, timed internally with monotonic `isb; mrs cntvct_el0 / cntfrq_el0`.

### 1. Single 20-Market × 2,217-Product × 200-Agent Solve (`S = 1`, 867 Contraction Evals)

| Engine | Compute-Only (ms) | End-to-End Wall (ms) | Speedup vs Compute | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Raw ARM64 NEON (`dist/blp_arm64`)** | **4.51** | **6.58** | **1.00×** | 16,630 B binary, 433 NEON ops, 0 libc/libm |
| Python NumPy (Apple Accelerate AMX) | 10.25 | — | 2.28× slower | Matched SQUAREM-3 (`x @ A`, `A @ r`, `np.exp`) |
| Matched C (`clang -O3 -mcpu=native`) | 11.31 | 14.10 | 2.51× slower | Strict IEEE-754, identical `BLP1` format |
| Official `PyBLP` (`compute_delta` only) | 93.74 | — | 20.80× slower | Pure 20-market contraction, no Jacobian/SE |
| Official `PyBLP` (`Problem.solve("1s")`) | 1,276.25 | — | 283.17× slower | Full 1-step solve incl. analytic Jacobian & SE |

### 2. 64-Candidate Multi-Sigma BLP GMM Objective Sweep (`S = 64`, 62,157 Contractions, 28.4M `exp`)

| Engine | Compute-Only (ms) | Wall-Clock (ms) | Contractions / sec | Inversions / sec | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Raw ARM64 NEON (`dist/blp_arm64`)** | **308.15** | **310.87** | **201,711** | **207.7** | **1.00×** |
| Python NumPy (Apple Accelerate AMX) | 837.27 | — | 74,223 | 76.4 | 2.72× slower |
| Matched C (`clang -O3 -mcpu=native`) | 871.59 | 881.45 | 71,322 | 73.4 | 2.83× slower |
| Official `PyBLP` (`compute_delta`, 8×8 est.) | 7,126.14 | — | — | 10.7 | 23.13× slower |

*Note on why raw ARM64 NEON beats strict-IEEE-754 `clang -O3 -mcpu=native` by 2.83× on identical math:*
1. **4-wide (2×128-bit) NEON `exp_4d` (`< 4e-16` rel. err.):** All 18 Cody-Waite + degree-12 Horner constants stay permanently resident in `v14..v31`, eliminating 28.4M scalar `libm _exp` calls.
2. **4-row register-blocked NEON `FMLA.2D`:** Both `D = b' + A^T x` and `phi = A r` load 256-bit pairs (`ldp q`) across 4 product rows simultaneously with 8 independent accumulator registers (`v0..v7`), reusing `r[i..i+3]` 4× in registers while `clang -O3` without `-ffast-math` cannot reassociate the inner reduction `phi += Aj[i] * D[i]`.

---

## Numerical Parity Audit (Parity Class A)

Verified by [`tests/test_parity.py`](tests/test_parity.py) against live `PyBLP 1.3.0`, matched `clang -O3` C, and independent NumPy on the full 2,217-product dataset and all 64 GMM candidates:

| Comparison | Quantity | Max Abs Error | Max Rel Error | Parity Class |
| :--- | :--- | ---: | ---: | :---: |
| `blp_arm64` vs `PyBLP` | Mean utilities $\delta_j$ ($N = 2{,}217$) | `8.90e-13` | `1.65e-10` | **A** |
| `blp_arm64` vs `clang -O3` C | Mean utilities $\delta_j$ ($N = 2{,}217$) | `1.02e-14` | — | **A** |
| `blp_arm64` vs `NumPy` | Mean utilities $\delta_j$ ($N = 2{,}217$) | `1.15e-14` | — | **A** |
| `blp_arm64` vs observed $s_j^{\text{obs}}$ | Implied shares $\hat{s}_j$ ($N = 2{,}217$) | `7.44e-16` | — | **A** |
| `blp_arm64` vs `PyBLP` | 1-step GMM $Q(\theta)$ (first 8 candidates) | `5.37e-10` | `5.70e-13` | **A** |
| `blp_arm64` vs `clang -O3` C | 1-step GMM $Q(\theta)$ (all 64 candidates) | `1.29e-10` | `7.77e-14` | **A** |

Standalone FP64 math kernels (no `libm`): Cody-Waite + degree-12 Horner `exp` achieves `3.15e-16` max relative error over $[-500, 500]$; IEEE-754 mantissa-reduction + degree-9 hyperbolic-series `log` achieves `4.39e-16` max relative error over $[10^{-200}, 10^{200}]$.

---

## Verified ARM64 + NEON Disassembly (`otool -tvj dist/blp_arm64`)

Binary hygiene summary: **16,630 bytes** total (`6,512` B `__TEXT.__text` = **1,628 instructions**; `657` B `__TEXT.__const`), **433 128-bit NEON / `Q` instructions** (`114` `fmla.2d`, `78` `mov.16b`, `44` `ldp q`, `42` `ldr q`, `20` `fmul.2d`, `18` `stp q`, `17` `eor.16b`, `14` `dup.2d`, `12` `fmls.2d`, `10` `fmaxnm.2d`, `9` `fsub.2d`, `8` `fadd.2d`, `8` `faddp.2d`, `6` each of `fminnm.2d`/`frintn.2d`/`fcvtns.2d`/`add.2d`/`shl.2d`, `4` `fdiv.2d`, `3` `str q`, `2` `fneg.2d`), `nm -u` empty, `codesign -vvv` valid.

| Address | Hex Word | ARM64 / NEON Instruction | Kernel Role |
| :--- | :--- | :--- | :--- |
| `0x100001490` | `d5033fdf` | `isb` | Serialize hardware monotonic timer |
| `0x100001494` | `d53be040` | `mrs x0, CNTVCT_EL0` | Start compute-only cycle counter |
| `0x100001820` | `ad400560` | `ldp q0, q1, [x11]` | Load 4× FP64 $\mu_{ji}$ values |
| `0x100001828` | `4ee2d400` | `fsub.2d v0, v0, v2` | Shift $\mu_{ji} - c_i$ for overflow safety |
| `0x100001848` | `4e618842` | `frintn.2d v2, v2` | Round $k = \text{round}(x / \ln 2)$ |
| `0x100001850` | `4e61a844` | `fcvtns.2d v4, v2` | Convert $k$ to signed `int64x2` |
| `0x100001858` | `4ef3cc40` | `fmls.2d v0, v2, v19` | Cody-Waite high reduction $x - k \cdot \ln 2_{\text{hi}}$ |
| `0x100001930` | `4eee8484` | `add.2d v4, v4, v14` | Add IEEE-754 exponent bias (`+1023`) |
| `0x100001938` | `4f745484` | `shl.2d v4, v4, #0x34` | Shift into exponent bits ($2^k$) |
| `0x100001940` | `6e64dcc0` | `fmul.2d v0, v6, v4` | Reconstruct $2^k \cdot p(r)$ |
| `0x1000023b4` | `acc14490` | `ldp q16, q17, [x4], #0x20` | Load 4× FP64 agent weights $r_i = w_i / D_i$ |
| `0x1000023b8` | `acc14c12` | `ldp q18, q19, [x0], #0x20` | Load row $j$ of $A_{ji}$ |
| `0x1000023bc` | `4e70ce40` | `fmla.2d v0, v18, v16` | Accumulate $\phi_j$ (row $j$ of 4-row block) |
| `0x1000023c8` | `4e70ce82` | `fmla.2d v2, v20, v16` | Accumulate $\phi_{j+1}$ reusing `v16` |
| `0x1000023d4` | `4e70cec4` | `fmla.2d v4, v22, v16` | Accumulate $\phi_{j+2}$ reusing `v16` |
| `0x1000023e0` | `4e70cf06` | `fmla.2d v6, v24, v16` | Accumulate $\phi_{j+3}$ reusing `v16` |
| `0x1000023f4` | `7e70d810` | `faddp.2d d16, v0` | Horizontal NEON lane reduction $\to \phi_j$ |
| `0x100002820` | `d4001001` | `svc #0x80` | Direct XNU kernel syscall (zero `libc`) |

---

## Reproduction

```bash
# 1. Run all 6 verification gates (reproducible ARM64 build, clang -O3 C,
#    data manifest SHA-256, binary hygiene/codesign/NEON audit, Class A parity vs PyBLP, lint)
./scripts/verify.sh

# 2. Run standalone raw ARM64 NEON binary directly (zero Python/libc needed)
./dist/blp_arm64 data/blp1995_single.bin /tmp/out_single.bin
./dist/blp_arm64 data/blp1995_sweep64.bin /tmp/out_sweep64.bin

# 3. Re-run full multi-engine benchmark & regenerate benchmark figure
uv run --python 3.12 --with pyblp --with numpy --with pandas python scripts/benchmark.py
uv run --python 3.12 --with numpy --with matplotlib python scripts/make_chart.py
```

---

## Scope, Limitations & Where We Lose

1. **Platform lock-in:** `dist/blp_arm64` emits raw macOS Apple Silicon (`arm64`) Mach-O executables with XNU BSD syscalls (`svc #0x80`). It does not run on x86_64 or Linux without porting the Mach-O wrapper to ELF and Linux syscall numbers.
2. **Inner loop only (no full outer optimizer / supply side):** `blp_arm64` implements the BLP inner market-share contraction (SQUAREM-3) and concentrated 1-step GMM objective evaluation $Q(\theta)$ across arbitrary candidate sweeps. It does not replace `PyBLP`'s full feature surface: outer quasi-Newton optimization (`L-BFGS-B`), analytic GMM gradients/Hessians, 2-step optimal weighting updates, micro-moments, nested logit ($\rho$), or Bertrand-Nash supply-side markup/merger counterfactuals.
3. **Single-core execution & `I % 8 == 0` alignment:** Our raw binary runs single-threaded on one Apple M4 performance core and expects agent count $I$ per market to be a multiple of 8 (exact for BLP 1995's $I = 200$; odd $I$ requires zero-weight padding).
4. **Where `clang` / BLAS / GPU win:** On much larger markets (e.g., $J \ge 2{,}000, I \ge 4{,}000$), Apple Accelerate's AMX matrix co-processor (`cblas_dgemv` / `cblas_dgemm` in multi-market batched calls) or GPU Metal/CUDA kernels will surpass single-core 128-bit NEON. Likewise, compiling C with `-ffast-math` plus Apple Accelerate `vForce` `vvexp` would close most of the gap against our hand-encoded NEON loop at the cost of relaxing strict IEEE-754 compliance and adding dynamic library dependencies.

---

## Citations

- Berry, S., Levinsohn, J., & Pakes, A. (1995). *Automobile Prices in Market Equilibrium*. **Econometrica**, 63(4), 841–890.
- Conlon, C., & Gortmaker, J. (2020). *Best Practices for Differentiated Products Demand Estimation with PyBLP*. **The RAND Journal of Economics**, 51(4), 1108–1161.
- Varadhan, R., & Roland, C. (2008). *Simple and Globally Convergent Methods for Accelerating the Convergence of Any EM Algorithm*. **Scandinavian Journal of Statistics**, 35(2), 335–353.
