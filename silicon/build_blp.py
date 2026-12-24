"""Pure raw ARM64+NEON machine-code builder for `dist/blp_arm64`.

Emits a standalone macOS Apple Silicon Mach-O executable directly from Python
stdlib (zero clang, zero as, zero ld, zero libc, zero libm; `nm -u` empty):
  - Direct XNU BSD syscalls (`svc #0x80`) for open/lseek/mmap/write/close/exit
  - Overflow-checked input header, bounds, alignment (`I >= 8, I % 8 == 0`), and
    monotonic market-offset validation before touching payload memory
  - Hardware monotonic timer (`isb` + `mrs cntvct_el0` / `cntfrq_el0`)
  - 4-wide (2x128-bit) NEON FP64 Cody-Waite + degree-12 Horner `exp` (max rel err
    3.41e-16 on [-500, 500], NaN-preserving, proper underflow-to-zero for x < -708)
  - Full-precision FP64 IEEE-754 `log` with NaN / negative / +-0 / +Inf / subnormal guards
  - 4-row register-blocked 128-bit NEON `FMLA.2D` contraction kernel
  - NaN-safe Varadhan-Roland (2008) SQUAREM-3 fixed-point accelerator with explicit
    convergence status (`converged`, `unconverged_markets`) + concentrated GMM sweep
  - Non-finite-safe 17-digit scientific FP64 stdout formatter (`nan`/`inf`/`-inf`)
"""

from __future__ import annotations

import json
import math
import pathlib

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    MAP_ANON,
    MAP_PRIVATE,
    PROT_READ,
    PROT_WRITE,
    SYS_MMAP,
    SYS_WRITE,
    emit_exit,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

BLP_MAGIC = 0x0035393931504C42  # "BLP1995\0"

# State struct byte offsets off x28 (all 8-byte aligned, <= 512 bytes)
ST_ARGV1 = 0
ST_ARGV2 = 8
ST_BASE = 16
ST_FSIZE = 24
ST_T = 32
ST_N = 40
ST_I = 48
ST_K = 56
ST_M = 64
ST_S = 72
ST_MAX_ITERS = 80
ST_TOL = 88
ST_OFFS = 96
ST_SOBS = 104
ST_LOGSOBS = 112
ST_DINIT = 120
ST_X2 = 128
ST_V = 136
ST_WAG = 144
ST_MIV = 152
ST_WGMM = 160
ST_THETAS = 168
ST_JMAX = 176
ST_A = 184
ST_CCOL = 192
ST_BVEC = 200
ST_DVEC = 208
ST_XVEC = 216
ST_DCUR = 224
ST_D1 = 232
ST_D2 = 240
ST_DTRY = 248
ST_DNEW = 256
ST_DALL = 264
ST_GVEC = 272
ST_OUTBUF = 280
ST_OUTBYTES = 288
ST_QOUT = 296
ST_DOUT = 304
ST_SHOUT = 312
ST_ITOUT = 320
ST_TSTART = 328
ST_TEND = 336
ST_FREQ = 344
ST_TOTEVALS = 352
ST_CUR_J = 360
ST_CUR_WT = 368
ST_CUR_LOGS = 376
ST_CUR_SHOUT = 384
ST_CUR_S = 392
ST_CUR_T = 400
ST_CUR_AOFF = 408
ST_CUR_SEVALS = 416
ST_CUR_MEVALS = 424
ST_UNCONV = 432
ST_SIZE = 512


def _add_math_constants(asm: Arm64Asm) -> None:
    """Register all 16-byte-aligned NEON & scalar FP64 constants in rodata."""
    # exp_2d constants (loaded into v14..v31)
    asm.add_f64x2_const("k_exp_lo", -708.0)
    asm.add_f64x2_const("k_exp_hi", 709.0)
    asm.add_f64x2_const("k_inv_ln2", 1.44269504088896340736)
    asm.add_f64x2_const("k_ln2_hi", float.fromhex("0x1.62e42fee00000p-1"))
    asm.add_f64x2_const("k_ln2_lo", 1.90821492927058770002e-10)
    asm.add_f64x2_const("k_one", 1.0)
    for deg in range(2, 13):
        asm.add_f64x2_const(f"k_inv_f{deg}", 1.0 / math.factorial(deg))

    # log_d constants
    asm.add_f64_const("k_sqrt2", math.sqrt(2.0))
    asm.add_f64_const("k_half", 0.5)
    asm.add_f64_const("k_two", 2.0)
    asm.add_f64_const("k_two54", float(1 << 54))
    asm.add_f64_const("k_ln2_hi_s", float.fromhex("0x1.62e42fee00000p-1"))
    asm.add_f64_const("k_ln2_lo_s", 1.90821492927058770002e-10)
    for k in (19, 17, 15, 13, 11, 9, 7, 5, 3, 1):
        asm.add_f64_const(f"k_inv_{k}", 1.0 / float(k))

    # SQUAREM & printing constants
    asm.add_f64_const("k_vv_min", 1e-30)
    asm.add_f64_const("k_neg1", -1.0)
    asm.add_f64_const("k_neg64", -64.0)
    asm.add_f64_const("k_neg2", -2.0)
    asm.add_f64_const("k_bound100", 100.0)
    asm.add_f64_const("k_1000", 1000.0)
    asm.add_f64_const("k_ten", 10.0)
    asm.add_f64_const("k_1e16", 1e16)
    asm.add_f64_const("k_1e_neg16", 1e-16)
    asm.add_f64_const("k_zero", 0.0)


def _load_exp_const_regs(asm: Arm64Asm) -> None:
    """Preload all 18 exp_2d constants permanently into v14..v31.

    Uses x9 as temp for integer bias 1023.
    v14 = int64x2(1023)
    v15 = f64x2(1.0)
    v16 = -708.0, v17 = +709.0, v18 = inv_ln2, v19 = ln2_hi, v20 = ln2_lo
    v21..v31 = 1/12! .. 1/2!
    """
    asm.movz(9, 1023)
    asm.dup_2d_gp(14, 9)
    asm.ldr_q_lit(15, "k_one")
    asm.ldr_q_lit(16, "k_exp_lo")
    asm.ldr_q_lit(17, "k_exp_hi")
    asm.ldr_q_lit(18, "k_inv_ln2")
    asm.ldr_q_lit(19, "k_ln2_hi")
    asm.ldr_q_lit(20, "k_ln2_lo")
    for idx, deg in enumerate(range(12, 1, -1)):  # 12 -> v21, ..., 2 -> v31
        asm.ldr_q_lit(21 + idx, f"k_inv_f{deg}")


def _emit_inline_exp_4d(asm: Arm64Asm) -> None:
    """Compute 4x FP64 exp in-place on (v0.2d, v1.2d) -> (v0.2d, v1.2d).

    Requires v14..v31 preloaded via `_load_exp_const_regs`.
    NaN-preserving (`fmax.2d`/`fmin.2d`) and underflows `x < -708.0` cleanly to `0.0`.
    Clobbers v2..v11. Preserves v12..v31 and all GP registers.
    """
    # Detect true underflow (x < -708.0; false for NaN) before clamping
    asm.fcmgt_2d(10, 16, 0)  # mask0 = (-708.0 > v0)
    asm.fcmgt_2d(11, 16, 1)  # mask1 = (-708.0 > v1)

    # NaN-propagating clamp to [-708, 709]
    asm.fmax_2d(0, 0, 16)
    asm.fmax_2d(1, 1, 16)
    asm.fmin_2d(0, 0, 17)
    asm.fmin_2d(1, 1, 17)

    # k = round(x / ln2); r = (x - k*ln2_hi) - k*ln2_lo
    asm.fmul_2d(2, 0, 18)
    asm.fmul_2d(3, 1, 18)
    asm.frintn_2d(2, 2)
    asm.frintn_2d(3, 3)
    asm.fcvtns_2d(4, 2)
    asm.fcvtns_2d(5, 3)
    asm.fmls_2d(0, 2, 19)
    asm.fmls_2d(1, 3, 19)
    asm.fmls_2d(0, 2, 20)
    asm.fmls_2d(1, 3, 20)

    # Degree-12 Horner with ping-pong accumulators (v6/v7 <-> v8/v9)
    asm.orr_v16b(6, 21, 21)
    asm.orr_v16b(7, 21, 21)
    coeff_regs = list(range(22, 32)) + [15, 15]
    cur0, cur1 = 6, 7
    nxt0, nxt1 = 8, 9
    for creg in coeff_regs:
        asm.orr_v16b(nxt0, creg, creg)
        asm.orr_v16b(nxt1, creg, creg)
        asm.fmla_2d(nxt0, cur0, 0)
        asm.fmla_2d(nxt1, cur1, 1)
        cur0, nxt0 = nxt0, cur0
        cur1, nxt1 = nxt1, cur1

    # Scale by 2^k: ((ki + 1023) << 52) as IEEE-754 FP64
    asm.add_2d(4, 4, 14)
    asm.add_2d(5, 5, 14)
    asm.shl_2d(4, 4, 52)
    asm.shl_2d(5, 5, 52)
    asm.fmul_2d(0, cur0, 4)
    asm.fmul_2d(1, cur1, 5)

    # Zero true underflow lanes (x < -708.0) while preserving NaN
    asm.bic_v16b(0, 0, 10)
    asm.bic_v16b(1, 1, 11)


def _emit_inline_exp_2d(asm: Arm64Asm) -> None:
    """Compute 2x FP64 exp in-place on v0.2d -> v0.2d (constants in v14..v31).

    NaN-preserving (`fmax.2d`/`fmin.2d`) and underflows `x < -708.0` cleanly to `0.0`.
    Clobbers v2, v3, v4, v6, v7. Preserves v1, v5, v8..v31.
    """
    asm.fcmgt_2d(3, 16, 0)  # mask = (-708.0 > v0)
    asm.fmax_2d(0, 0, 16)
    asm.fmin_2d(0, 0, 17)
    asm.fmul_2d(2, 0, 18)
    asm.frintn_2d(2, 2)
    asm.fcvtns_2d(4, 2)
    asm.fmls_2d(0, 2, 19)
    asm.fmls_2d(0, 2, 20)

    asm.orr_v16b(6, 21, 21)
    coeff_regs = list(range(22, 32)) + [15, 15]
    cur, nxt = 6, 7
    for creg in coeff_regs:
        asm.orr_v16b(nxt, creg, creg)
        asm.fmla_2d(nxt, cur, 0)
        cur, nxt = nxt, cur

    asm.add_2d(4, 4, 14)
    asm.shl_2d(4, 4, 52)
    asm.fmul_2d(0, cur, 4)
    asm.bic_v16b(0, 0, 3)


def _emit_log_d_subroutine(asm: Arm64Asm) -> None:
    """Standalone raw ARM64 FP64 ln(d0) -> d0 with full IEEE-754 domain guards.

    Handles NaN, negative inputs (returns qNaN), +-0.0 (returns -Inf), +Inf (returns +Inf),
    and positive subnormals (normalizes via 2^54 scaling).
    Preserves all callee-saved regs (x19-x28, d8-d15) and x4-x18.
    Clobbers x0-x3, d0-d6.
    """
    asm.label("_log_d")
    asm.fmov_x_d(0, 0)  # x0 = raw uint64 bits of x

    # Sign bit check: negative or -0.0 or -NaN
    asm.tbz(0, 63, "_log_d_nonneg")
    asm.lsl_imm(1, 0, 1)  # drop sign bit
    asm.cbz(1, "_log_d_ret_neginf")  # -0.0 -> -Inf
    asm.label("_log_d_ret_nan")
    asm.mov_imm64(0, 0x7FF8000000000000)  # canonical qNaN
    asm.fmov_d_x(0, 0)
    asm.ret()

    asm.label("_log_d_ret_neginf")
    asm.mov_imm64(0, 0xFFF0000000000000)  # -Inf
    asm.fmov_d_x(0, 0)
    asm.ret()

    asm.label("_log_d_nonneg")
    asm.cbz(0, "_log_d_ret_neginf")  # +0.0 -> -Inf
    asm.lsr_imm(1, 0, 52)  # x1 = biased exponent (0..2047)
    asm.movz(2, 0x7FF)
    asm.cmp(1, 2)
    asm.b_cond("ne", "_log_d_finite")
    # exp == 0x7FF: +Inf if mantissa == 0, else +NaN
    asm.mov_imm64(2, 0x000FFFFFFFFFFFFF)
    asm.and_reg(2, 0, 2)
    asm.cbnz(2, "_log_d_ret_nan")
    asm.ret()  # d0 already holds +Inf

    asm.label("_log_d_finite")
    asm.movz(3, 1023)  # bias for normal numbers
    asm.cbnz(1, "_log_d_normal")
    # Positive subnormal: multiply by 2^54 to normalize, adjust bias by +54
    asm.ldr_d_lit(2, "k_two54")
    asm.fmul_d(0, 0, 2)
    asm.fmov_x_d(0, 0)
    asm.lsr_imm(1, 0, 52)
    asm.movz(3, 1077)  # 1023 + 54

    asm.label("_log_d_normal")
    asm.sub(1, 1, 3)  # x1 = signed int64 exponent e

    # m_bits = (u & 0x000FFFFFFFFFFFFF) | 0x3FF0000000000000
    asm.mov_imm64(2, 0x000FFFFFFFFFFFFF)
    asm.and_reg(0, 0, 2)
    asm.mov_imm64(2, 0x3FF0000000000000)
    asm.orr_reg(0, 0, 2)
    asm.fmov_d_x(1, 0)  # d1 = m in [1, 2)

    # If m > sqrt(2): m *= 0.5; e += 1
    asm.ldr_d_lit(2, "k_sqrt2")
    asm.fcmp_d(1, 2)
    asm.b_cond("le", "_log_d_m_ok")
    asm.ldr_d_lit(3, "k_half")
    asm.fmul_d(1, 1, 3)
    asm.add_imm(1, 1, 1)
    asm.label("_log_d_m_ok")

    # t = (m - 1) / (m + 1); s = t * t
    asm.ldr_d_lit(2, "k_inv_1")  # 1.0
    asm.fsub_d(3, 1, 2)  # m - 1
    asm.fadd_d(4, 1, 2)  # m + 1
    asm.fdiv_d(3, 3, 4)  # d3 = t
    asm.fmul_d(4, 3, 3)  # d4 = s = t^2

    # Horner: p = 1/19; for k in 17, 15, ..., 1: p = p * s + 1/k
    asm.ldr_d_lit(5, "k_inv_19")
    for k in (17, 15, 13, 11, 9, 7, 5, 3, 1):
        asm.ldr_d_lit(6, f"k_inv_{k}")
        asm.fmadd_d(5, 5, 4, 6)

    # ln_m = 2.0 * t * p
    asm.ldr_d_lit(6, "k_two")
    asm.fmul_d(3, 3, 6)
    asm.fmul_d(0, 3, 5)  # d0 = ln_m

    # return (e * ln2_lo + ln_m) + e * ln2_hi
    asm.scvtf_d_x(2, 1)  # d2 = (double)e
    asm.ldr_d_lit(3, "k_ln2_lo_s")
    asm.ldr_d_lit(4, "k_ln2_hi_s")
    asm.fmadd_d(0, 2, 3, 0)
    asm.fmadd_d(0, 2, 4, 0)
    asm.ret()


def _emit_print_f64_17_subroutine(asm: Arm64Asm) -> None:
    """Print D0 in 17-significant-digit scientific format `[-]d.dddddddddddddddde+-dd` via SYS_write.

    Guards against NaN / +Inf / -Inf (prints `nan`, `inf`, `-inf` without looping).
    Zero libc! Preserves x19-x28, d8-d15, FP, LR. Clobbers x0-x16, d0-d5.
    """
    asm.label("_print_f64_17")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)  # buffer at SP[0..63]

    # Guard non-finite inputs first via raw IEEE-754 exponent bits (0x7FF)
    asm.fmov_x_d(9, 0)
    asm.ubfx(10, 9, 52, 11)
    asm.movz(11, 0x7FF)
    asm.cmp(10, 11)
    asm.b_cond("ne", "_pf17_is_finite")
    asm.mov_imm64(11, 0x000FFFFFFFFFFFFF)
    asm.and_reg(11, 9, 11)
    asm.cbnz(11, "_pf17_print_nan")
    asm.tbnz(9, 63, "_pf17_print_neginf")
    emit_write_literal(asm, "s_pf17_inf", b"inf")
    asm.b("_pf17_ret")
    asm.label("_pf17_print_neginf")
    emit_write_literal(asm, "s_pf17_neginf", b"-inf")
    asm.b("_pf17_ret")
    asm.label("_pf17_print_nan")
    emit_write_literal(asm, "s_pf17_nan", b"nan")
    asm.label("_pf17_ret")
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_pf17_is_finite")
    # Check if d0 == 0.0
    asm.fcmp_d_zero(0)
    asm.b_cond("ne", "_pf17_nonzero")
    asm.movz(9, ord("0"))
    asm.strb(9, SP, 0)
    asm.movz(0, 1)
    asm.add_imm(1, SP, 0)
    asm.movz(2, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b("_pf17_ret")

    asm.label("_pf17_nonzero")
    # x8 = cursor into SP buffer
    asm.add_imm(8, SP, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_pf17_pos")
    asm.movz(9, ord("-"))
    asm.strb_post(9, 8, 1)
    asm.fneg_d(0, 0)
    asm.label("_pf17_pos")

    # Normalize finite positive d0 into [1.0, 10.0), tracking signed decimal exponent in x9
    asm.movz(9, 0)  # exp10 = 0
    asm.ldr_d_lit(1, "k_1e16")
    asm.ldr_d_lit(2, "k_1e_neg16")
    asm.ldr_d_lit(3, "k_ten")
    asm.ldr_d_lit(4, "k_inv_1")  # 1.0

    # Coarse down: while d0 >= 1e16: d0 /= 1e16; exp10 += 16
    asm.label("_pf17_big16")
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_pf17_big1")
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(9, 9, 16)
    asm.b("_pf17_big16")

    # Fine down: while d0 >= 10.0: d0 /= 10.0; exp10 += 1
    asm.label("_pf17_big1")
    asm.fcmp_d(0, 3)
    asm.b_cond("lt", "_pf17_sm16")
    asm.fdiv_d(0, 0, 3)
    asm.add_imm(9, 9, 1)
    asm.b("_pf17_big1")

    # Coarse up: while d0 < 1e-16: d0 *= 1e16; exp10 -= 16
    asm.label("_pf17_sm16")
    asm.fcmp_d(0, 2)
    asm.b_cond("ge", "_pf17_sm1")
    asm.fmul_d(0, 0, 1)
    asm.sub_imm(9, 9, 16)
    asm.b("_pf17_sm16")

    # Fine up: while d0 < 1.0: d0 *= 10.0; exp10 -= 1
    asm.label("_pf17_sm1")
    asm.fcmp_d(0, 4)
    asm.b_cond("ge", "_pf17_normed")
    asm.fmul_d(0, 0, 3)
    asm.sub_imm(9, 9, 1)
    asm.b("_pf17_sm1")

    asm.label("_pf17_normed")
    # sig = round(d0 * 1e16) in [10^16, 10^17]
    asm.fmul_d(0, 0, 1)
    asm.fcvtns_x_d(10, 0)  # x10 = sig
    asm.mov_imm64(11, 100_000_000_000_000_000)  # 10^17
    asm.cmp(10, 11)
    asm.b_cond("lt", "_pf17_sig_ok")
    asm.movz(12, 10)
    asm.udiv(10, 10, 12)
    asm.add_imm(9, 9, 1)
    asm.label("_pf17_sig_ok")

    # Write 17 digits into SP+40..SP+56 backwards, then emit d[0] + '.' + d[1..16]
    asm.add_imm(13, SP, 57)
    asm.movz(12, 10)
    asm.movz(14, 17)
    asm.label("_pf17_dloop")
    asm.udiv(6, 10, 12)
    asm.msub(7, 6, 12, 10)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(13, 13, 1)
    asm.strb(7, 13, 0)
    asm.mov(10, 6)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_pf17_dloop")

    # Emit first digit, '.', and remaining 16 digits into x8
    asm.ldrb(7, 13, 0)
    asm.strb_post(7, 8, 1)
    asm.movz(7, ord("."))
    asm.strb_post(7, 8, 1)
    asm.add_imm(13, 13, 1)
    asm.movz(14, 16)
    asm.label("_pf17_copy16")
    asm.ldrb(7, 13, 0)
    asm.add_imm(13, 13, 1)
    asm.strb_post(7, 8, 1)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_pf17_copy16")

    # Emit 'e', '+' or '-', and 2+ exponent digits
    asm.movz(7, ord("e"))
    asm.strb_post(7, 8, 1)
    asm.cmp_imm(9, 0)
    asm.b_cond("ge", "_pf17_epos")
    asm.movz(7, ord("-"))
    asm.strb_post(7, 8, 1)
    asm.neg(9, 9)
    asm.b("_pf17_edig")
    asm.label("_pf17_epos")
    asm.movz(7, ord("+"))
    asm.strb_post(7, 8, 1)

    asm.label("_pf17_edig")
    asm.movz(12, 100)
    asm.cmp(9, 12)
    asm.b_cond("lt", "_pf17_e2")
    asm.udiv(6, 9, 12)
    asm.msub(9, 6, 12, 9)
    asm.add_imm(6, 6, 48)
    asm.strb_post(6, 8, 1)
    asm.label("_pf17_e2")
    asm.movz(12, 10)
    asm.udiv(6, 9, 12)
    asm.msub(7, 6, 12, 9)
    asm.add_imm(6, 6, 48)
    asm.add_imm(7, 7, 48)
    asm.strb_post(6, 8, 1)
    asm.strb_post(7, 8, 1)

    # SYS_write(1, SP, x8 - SP)
    asm.add_imm(1, SP, 0)
    asm.sub(2, 8, 1)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b("_pf17_ret")


def _emit_checked_mul_subroutine(asm: Arm64Asm) -> None:
    """Unsigned 64-bit checked multiply: x0 = x0 * x1; exits with code 3 on overflow.

    Clobbers x2 only. Preserves x1, x3-x28.
    """
    asm.label("_checked_mul")
    asm.umulh(2, 0, 1)
    asm.cbz(2, "_cmul_ok")
    emit_exit(asm, 3)
    asm.label("_cmul_ok")
    asm.mul(0, 0, 1)
    asm.ret()


def _emit_contract_step_subroutine(asm: Arm64Asm) -> None:
    """Hot 128-bit NEON 4-row-blocked BLP contraction evaluation F(delta) -> delta_next.

    Inputs:
      x0 = delta_in ptr
      x1 = delta_next ptr
      x2 = shares_out ptr (0 if not needed)
      x28 = STATE ptr
    Output:
      d0 = max_j |delta_next[j] - delta_in[j]| (NaN-propagating via `fmax`)
    Preserves x19-x28, d8-d15, FP, LR.
    """
    asm.label("_blp_contract")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)

    asm.mov(19, 0)  # x19 = delta_in
    asm.mov(20, 1)  # x20 = delta_next
    asm.mov(21, 2)  # x21 = shares_out (or 0)
    asm.ldr(22, 28, ST_CUR_J)  # x22 = J (>= 1 validated)
    asm.ldr(23, 28, ST_I)  # x23 = I (>= 8, multiple of 8 validated)
    asm.ldr(24, 28, ST_A)  # x24 = A base
    asm.ldr(25, 28, ST_XVEC)  # x25 = x_vec
    asm.ldr(26, 28, ST_DVEC)  # x26 = D_vec

    # ---- Phase A: d_shift = max(0.0, max_j delta_in[j]) -> d8 (NaN-propagating `fmax`) ----
    asm.ldr_d_lit(8, "k_zero")
    asm.mov(0, 19)
    asm.mov(1, 22)
    asm.label("_cs_max_loop")
    asm.ldr_d_post(1, 0, 8)
    asm.fmax_d(8, 8, 1)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_cs_max_loop")

    # ---- Phase B: x_vec[j] = exp(delta_in[j] - d_shift) via NEON exp_2d, s_shift = exp(-d_shift) -> d9 ----
    _load_exp_const_regs(asm)
    asm.dup_2d_elem0(10, 8)  # v10.2d = {d_shift, d_shift}

    asm.fneg_d(0, 8)
    asm.dup_2d_elem0(0, 0)
    _emit_inline_exp_2d(asm)
    asm.fmov_d(9, 0)  # d9 = s_shift

    # Compute x_vec[0..J-1] in pairs of 2 (safe because x_vec & delta buffers have +4 padding)
    asm.mov(0, 19)  # src = delta_in
    asm.mov(1, 25)  # dst = x_vec
    asm.add_imm(2, 22, 1)
    asm.lsr_imm(2, 2, 1)  # pairs = (J + 1) // 2
    asm.label("_cs_x_loop")
    asm.ldr_q_post(0, 0, 16)
    asm.fsub_2d(0, 0, 10)
    _emit_inline_exp_2d(asm)
    asm.str_q_post(0, 1, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_cs_x_loop")

    # ---- Phase C1: D[0..I-1] = b[0..I-1] * s_shift (8 doubles per iter, NEON) ----
    asm.dup_2d_elem0(16, 9)  # v16.2d = {s_shift, s_shift}
    asm.ldr(0, 28, ST_BVEC)  # ptr_b
    asm.mov(1, 26)  # ptr_D
    asm.lsr_imm(2, 23, 3)  # I / 8
    asm.label("_cs_initD_loop")
    asm.ldp_q_post(0, 1, 0, 32)
    asm.ldp_q_post(2, 3, 0, 32)
    asm.fmul_2d(0, 0, 16)
    asm.fmul_2d(1, 1, 16)
    asm.fmul_2d(2, 2, 16)
    asm.fmul_2d(3, 3, 16)
    asm.stp_q_post(0, 1, 1, 32)
    asm.stp_q_post(2, 3, 1, 32)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_cs_initD_loop")

    # ---- Phase C2: D += A^T @ x (4-row register-blocked 128-bit NEON FMLA.2D) ----
    asm.lsl_imm(12, 23, 3)  # x12 = row_stride = I * 8 bytes
    asm.lsl_imm(13, 12, 2)  # x13 = 4 * row_stride
    asm.mov(10, 25)  # x10 = x_ptr
    asm.mov(11, 24)  # x11 = A_row_base
    asm.lsr_imm(14, 22, 2)  # x14 = J // 4
    asm.cbz(14, "_cs_D_rem")

    asm.label("_cs_D_4row_loop")
    asm.ldp_d(16, 17, 10, 0)
    asm.ldp_d(18, 19, 10, 16)
    asm.add_imm(10, 10, 32)
    asm.dup_2d_elem0(16, 16)
    asm.dup_2d_elem0(17, 17)
    asm.dup_2d_elem0(18, 18)
    asm.dup_2d_elem0(19, 19)

    asm.mov(0, 11)  # p0 = row j
    asm.add(1, 0, 12)  # p1 = row j+1
    asm.add(2, 1, 12)  # p2 = row j+2
    asm.add(3, 2, 12)  # p3 = row j+3
    asm.mov(4, 26)  # pD = D_vec
    asm.lsr_imm(5, 23, 3)  # I / 8

    asm.label("_cs_D_4row_inner")
    asm.ldp_q(0, 1, 4, 0)
    asm.ldp_q(2, 3, 4, 32)

    asm.ldp_q_post(4, 5, 0, 32)
    asm.ldp_q_post(6, 7, 0, 32)
    asm.fmla_2d(0, 4, 16)
    asm.fmla_2d(1, 5, 16)
    asm.fmla_2d(2, 6, 16)
    asm.fmla_2d(3, 7, 16)

    asm.ldp_q_post(4, 5, 1, 32)
    asm.ldp_q_post(6, 7, 1, 32)
    asm.fmla_2d(0, 4, 17)
    asm.fmla_2d(1, 5, 17)
    asm.fmla_2d(2, 6, 17)
    asm.fmla_2d(3, 7, 17)

    asm.ldp_q_post(4, 5, 2, 32)
    asm.ldp_q_post(6, 7, 2, 32)
    asm.fmla_2d(0, 4, 18)
    asm.fmla_2d(1, 5, 18)
    asm.fmla_2d(2, 6, 18)
    asm.fmla_2d(3, 7, 18)

    asm.ldp_q_post(4, 5, 3, 32)
    asm.ldp_q_post(6, 7, 3, 32)
    asm.fmla_2d(0, 4, 19)
    asm.fmla_2d(1, 5, 19)
    asm.fmla_2d(2, 6, 19)
    asm.fmla_2d(3, 7, 19)

    asm.stp_q_post(0, 1, 4, 32)
    asm.stp_q_post(2, 3, 4, 32)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_cs_D_4row_inner")

    asm.add(11, 11, 13)  # A_row_base += 4 * row_stride
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_cs_D_4row_loop")

    # Remainder rows (J % 4)
    asm.label("_cs_D_rem")
    asm.movz(15, 3)
    asm.and_reg(14, 22, 15)  # x14 = J & 3
    asm.cbz(14, "_cs_div")

    asm.label("_cs_D_1row_loop")
    asm.ldr_d_post(16, 10, 8)
    asm.dup_2d_elem0(16, 16)
    asm.mov(0, 11)
    asm.mov(4, 26)
    asm.lsr_imm(5, 23, 3)
    asm.label("_cs_D_1row_inner")
    asm.ldp_q(0, 1, 4, 0)
    asm.ldp_q(2, 3, 4, 32)
    asm.ldp_q_post(4, 5, 0, 32)
    asm.ldp_q_post(6, 7, 0, 32)
    asm.fmla_2d(0, 4, 16)
    asm.fmla_2d(1, 5, 16)
    asm.fmla_2d(2, 6, 16)
    asm.fmla_2d(3, 7, 16)
    asm.stp_q_post(0, 1, 4, 32)
    asm.stp_q_post(2, 3, 4, 32)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_cs_D_1row_inner")
    asm.add(11, 11, 12)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_cs_D_1row_loop")

    # ---- Phase D: D[i] = w[i] / D[i] (r_i overwrites D_vec, 8 doubles per iter) ----
    asm.label("_cs_div")
    asm.ldr(0, 28, ST_CUR_WT)  # w_t
    asm.mov(1, 26)  # D_vec
    asm.lsr_imm(2, 23, 3)
    asm.label("_cs_div_loop")
    asm.ldp_q_post(0, 1, 0, 32)
    asm.ldp_q_post(2, 3, 0, 32)
    asm.ldp_q(4, 5, 1, 0)
    asm.ldp_q(6, 7, 1, 32)
    asm.fdiv_2d(0, 0, 4)
    asm.fdiv_2d(1, 1, 5)
    asm.fdiv_2d(2, 2, 6)
    asm.fdiv_2d(3, 3, 7)
    asm.stp_q_post(0, 1, 1, 32)
    asm.stp_q_post(2, 3, 1, 32)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_cs_div_loop")

    # ---- Phase E: phi = A @ r (4-row register-blocked NEON FMLA.2D) + log update ----
    # d9 = max_diff = 0.0; d8 still holds d_shift!
    asm.ldr_d_lit(9, "k_zero")
    asm.movz(10, 0)  # j = 0 (_log_d only clobbers x0-x3, d0-d6!)
    asm.mov(11, 24)  # x11 = A_row_base
    asm.lsl_imm(12, 23, 3)  # x12 = row_stride = I * 8
    asm.lsl_imm(13, 12, 2)  # x13 = 4 * row_stride
    asm.ldr(15, 28, ST_CUR_LOGS)  # x15 = log_s_t base
    asm.lsr_imm(14, 22, 2)  # x14 = J // 4
    asm.cbz(14, "_cs_phi_rem")

    asm.label("_cs_phi_4row_loop")
    asm.eor_v16b(0, 0, 0)
    asm.eor_v16b(1, 1, 1)
    asm.eor_v16b(2, 2, 2)
    asm.eor_v16b(3, 3, 3)
    asm.eor_v16b(4, 4, 4)
    asm.eor_v16b(5, 5, 5)
    asm.eor_v16b(6, 6, 6)
    asm.eor_v16b(7, 7, 7)

    asm.mov(0, 11)  # p0
    asm.add(1, 0, 12)  # p1
    asm.add(2, 1, 12)  # p2
    asm.add(3, 2, 12)  # p3
    asm.mov(4, 26)  # ptr_r = D_vec
    asm.lsr_imm(5, 23, 2)  # I / 4 (4 doubles = 2 Q regs per iter)

    asm.label("_cs_phi_4row_inner")
    asm.ldp_q_post(16, 17, 4, 32)  # r[i..i+3]

    asm.ldp_q_post(18, 19, 0, 32)
    asm.fmla_2d(0, 18, 16)
    asm.fmla_2d(1, 19, 17)

    asm.ldp_q_post(20, 21, 1, 32)
    asm.fmla_2d(2, 20, 16)
    asm.fmla_2d(3, 21, 17)

    asm.ldp_q_post(22, 23, 2, 32)
    asm.fmla_2d(4, 22, 16)
    asm.fmla_2d(5, 23, 17)

    asm.ldp_q_post(24, 25, 3, 32)
    asm.fmla_2d(6, 24, 16)
    asm.fmla_2d(7, 25, 17)

    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_cs_phi_4row_inner")

    # Reduce 4 row accumulators into d16..d19 (preserved across _log_d!)
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(16, 0)
    asm.fadd_2d(2, 2, 3)
    asm.faddp_d(17, 2)
    asm.fadd_2d(4, 4, 5)
    asm.faddp_d(18, 4)
    asm.fadd_2d(6, 6, 7)
    asm.faddp_d(19, 6)

    for k in range(4):
        phi_reg = 16 + k
        asm.fmov_d(0, phi_reg)
        asm.bl("_log_d")  # d0 = log(phi_k); clobbers only x0-x3, d0-d6
        asm.ldr_d_reg_lsl3(1, 15, 10)  # d1 = log_s[j]
        asm.fsub_d(1, 1, 0)  # log_s - log(phi)
        asm.fadd_d(1, 1, 8)  # dn = log_s - log(phi) + d_shift
        asm.str_d_reg_lsl3(1, 20, 10)  # delta_next[j] = dn

        skip_sh = f"_cs_nosh4_{k}"
        asm.cbz(21, skip_sh)
        asm.ldr_d_reg_lsl3(2, 25, 10)
        asm.fmul_d(2, 2, phi_reg)
        asm.str_d_reg_lsl3(2, 21, 10)
        asm.label(skip_sh)

        # NaN-propagating max_diff = fmax(max_diff, |dn - delta_in[j]|)
        asm.ldr_d_reg_lsl3(2, 19, 10)
        asm.fsub_d(2, 1, 2)
        asm.fabs_d(2, 2)
        asm.fmax_d(9, 9, 2)
        asm.add_imm(10, 10, 1)

    asm.add(11, 11, 13)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_cs_phi_4row_loop")

    # Remainder rows (J % 4)
    asm.label("_cs_phi_rem")
    asm.movz(5, 3)
    asm.and_reg(14, 22, 5)
    asm.cbz(14, "_cs_done")

    asm.label("_cs_phi_1row_loop")
    asm.eor_v16b(0, 0, 0)
    asm.eor_v16b(1, 1, 1)
    asm.eor_v16b(2, 2, 2)
    asm.eor_v16b(3, 3, 3)
    asm.mov(0, 11)
    asm.mov(4, 26)
    asm.lsr_imm(5, 23, 3)  # I / 8
    asm.label("_cs_phi_1row_inner")
    asm.ldp_q_post(16, 17, 4, 32)
    asm.ldp_q_post(18, 19, 4, 32)
    asm.ldp_q_post(20, 21, 0, 32)
    asm.ldp_q_post(22, 23, 0, 32)
    asm.fmla_2d(0, 20, 16)
    asm.fmla_2d(1, 21, 17)
    asm.fmla_2d(2, 22, 18)
    asm.fmla_2d(3, 23, 19)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_cs_phi_1row_inner")

    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(2, 2, 3)
    asm.fadd_2d(0, 0, 2)
    asm.faddp_d(16, 0)  # d16 = phi

    asm.fmov_d(0, 16)
    asm.bl("_log_d")
    asm.ldr_d_reg_lsl3(1, 15, 10)
    asm.fsub_d(1, 1, 0)
    asm.fadd_d(1, 1, 8)
    asm.str_d_reg_lsl3(1, 20, 10)

    asm.cbz(21, "_cs_nosh1")
    asm.ldr_d_reg_lsl3(2, 25, 10)
    asm.fmul_d(2, 2, 16)
    asm.str_d_reg_lsl3(2, 21, 10)
    asm.label("_cs_nosh1")

    asm.ldr_d_reg_lsl3(2, 19, 10)
    asm.fsub_d(2, 1, 2)
    asm.fabs_d(2, 2)
    asm.fmax_d(9, 9, 2)
    asm.add_imm(10, 10, 1)
    asm.add(11, 11, 12)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_cs_phi_1row_loop")

    asm.label("_cs_done")
    asm.fmov_d(0, 9)  # return max_diff in d0
    asm.ldp_d(10, 11, SP, 16)
    asm.ldp_d(8, 9, SP, 0)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_memcpy_f64_subroutine(asm: Arm64Asm) -> None:
    """Copy x2 FP64 doubles from x1 (src) to x0 (dst). Clobbers x0-x3, q0."""
    asm.label("_copy_f64")
    asm.lsr_imm(3, 2, 1)  # pairs
    asm.cbz(3, "_copy_f64_tail")
    asm.label("_copy_f64_loop")
    asm.ldr_q_post(0, 1, 16)
    asm.str_q_post(0, 0, 16)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_copy_f64_loop")
    asm.label("_copy_f64_tail")
    asm.tbz(2, 0, "_copy_f64_done")
    asm.ldr_d(0, 1, 0)
    asm.str_d(0, 0, 0)
    asm.label("_copy_f64_done")
    asm.ret()


def build_blp_binary(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()
    _add_math_constants(asm)

    # =====================================================================
    # ENTRY POINT (`LC_MAIN`: x0 = argc, x1 = argv)
    # =====================================================================
    asm.label("_main")
    asm.cmp_imm(0, 3)
    asm.b_cond("ge", "_args_ok")
    emit_write_literal(asm, "s_usage", b"Usage: blp_arm64 <input.bin> <output.bin>\n")
    emit_exit(asm, 1)

    asm.label("_args_ok")
    asm.ldr(19, 1, 8)  # x19 = argv[1] (input.bin)
    asm.ldr(20, 1, 16)  # x20 = argv[2] (output.bin)

    # Open & mmap input file (min size 80 bytes)
    asm.mov(0, 19)
    asm.movz(1, 80)
    asm.bl("_open_mmap_ro")
    asm.mov(21, 0)  # x21 = mmap base
    asm.mov(22, 1)  # x22 = file size

    # Verify magic == BLP_MAGIC
    asm.ldr(0, 21, 0)
    asm.mov_imm64(1, BLP_MAGIC)
    asm.cmp(0, 1)
    asm.b_cond("ne", "_bad_input")

    # Load header dimensions & validate positive / alignment / finite tol BEFORE dereferencing payload
    asm.ldr(9, 21, 8)  # T
    asm.ldr(10, 21, 16)  # N
    asm.ldr(11, 21, 24)  # I
    asm.ldr(12, 21, 32)  # K
    asm.ldr(13, 21, 40)  # M
    asm.ldr(14, 21, 48)  # S
    asm.ldr(15, 21, 56)  # max_iters

    asm.cbz(9, "_bad_input")  # T >= 1
    asm.cbz(10, "_bad_input")  # N >= 1
    asm.cmp_imm(11, 8)
    asm.b_cond("lo", "_bad_input")  # I >= 8
    asm.movz(0, 7)
    asm.and_reg(0, 11, 0)
    asm.cbnz(0, "_bad_input")  # I % 8 == 0
    asm.cbz(12, "_bad_input")  # K >= 1
    asm.cbz(14, "_bad_input")  # S >= 1
    asm.cbz(15, "_bad_input")  # max_iters >= 1

    # Validate tol is finite and >= 0.0
    asm.ldr(0, 21, 64)  # raw bits of tol
    asm.ubfx(1, 0, 52, 11)
    asm.movz(2, 0x7FF)
    asm.cmp(1, 2)
    asm.b_cond("eq", "_bad_input")  # reject NaN or +-Inf
    asm.fmov_d_x(0, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("mi", "_bad_input")  # reject tol < 0.0

    # Overflow-checked validation of full input payload length against file_size (x22)
    # x24 = running byte offset starting at 80
    asm.movz(24, 80)

    def _check_section(nbytes_into_x0, align_after: bool = True) -> None:
        nbytes_into_x0()  # sets x0 = section byte length (overflow-checked)
        asm.adds(24, 24, 0)
        asm.b_cond("cs", "_bad_input")
        asm.cmp(24, 22)
        asm.b_cond("hi", "_bad_input")
        if align_after:
            asm.movz(0, 15)
            asm.adds(24, 24, 0)
            asm.b_cond("cs", "_bad_input")
            asm.movn(0, 15)
            asm.and_reg(24, 24, 0)
            asm.cmp(24, 22)
            asm.b_cond("hi", "_bad_input")

    # 1. market_offsets: (T + 1) * 8
    def _sz_offs() -> None:
        asm.movz(0, 1)
        asm.adds(0, 9, 0)
        asm.b_cond("cs", "_bad_input")
        asm.movz(1, 8)
        asm.bl("_checked_mul")

    _check_section(_sz_offs)

    # 2..4. s_obs, log_s_obs, delta_init: N * 8 each
    def _sz_n8() -> None:
        asm.mov(0, 10)
        asm.movz(1, 8)
        asm.bl("_checked_mul")

    _check_section(_sz_n8)
    _check_section(_sz_n8)
    _check_section(_sz_n8)

    # 5. X2: N * K * 8
    def _sz_x2() -> None:
        asm.mov(0, 10)
        asm.mov(1, 12)
        asm.bl("_checked_mul")
        asm.movz(1, 8)
        asm.bl("_checked_mul")

    _check_section(_sz_x2)

    # 6. V: T * K * I * 8
    def _sz_v() -> None:
        asm.mov(0, 9)
        asm.mov(1, 12)
        asm.bl("_checked_mul")
        asm.mov(1, 11)
        asm.bl("_checked_mul")
        asm.movz(1, 8)
        asm.bl("_checked_mul")

    _check_section(_sz_v)

    # 7. W_agents: T * I * 8
    def _sz_wag() -> None:
        asm.mov(0, 9)
        asm.mov(1, 11)
        asm.bl("_checked_mul")
        asm.movz(1, 8)
        asm.bl("_checked_mul")

    _check_section(_sz_wag)

    # 8. M_iv: M * N * 8
    def _sz_miv() -> None:
        asm.mov(0, 13)
        asm.mov(1, 10)
        asm.bl("_checked_mul")
        asm.movz(1, 8)
        asm.bl("_checked_mul")

    _check_section(_sz_miv)

    # 9. W_gmm: M * M * 8
    def _sz_wgmm() -> None:
        asm.mov(0, 13)
        asm.mov(1, 13)
        asm.bl("_checked_mul")
        asm.movz(1, 8)
        asm.bl("_checked_mul")

    _check_section(_sz_wgmm)

    # 10. thetas: S * K * 8 (final section: no trailing align requirement past EOF)
    def _sz_thetas() -> None:
        asm.mov(0, 14)
        asm.mov(1, 12)
        asm.bl("_checked_mul")
        asm.movz(1, 8)
        asm.bl("_checked_mul")

    _check_section(_sz_thetas, align_after=False)

    # Validate market_offsets[0..T]: offset[0] == 0, strictly monotonic, offset[t+1] <= N, offset[T] == N
    asm.add_imm(0, 21, 80)  # market_offsets ptr
    asm.ldr(2, 0, 0)
    asm.cbnz(2, "_bad_input")  # market_offsets[0] must be 0
    asm.movz(15, 0)  # J_max = 0
    asm.mov(1, 9)  # loop count = T (>= 1)
    asm.label("_jmax_loop")
    asm.ldr(2, 0, 0)  # prev
    asm.ldr(3, 0, 8)  # next
    asm.add_imm(0, 0, 8)
    asm.cmp(3, 2)
    asm.b_cond("ls", "_bad_input")  # require strictly monotonic (J_t >= 1)
    asm.cmp(3, 10)
    asm.b_cond("hi", "_bad_input")  # require offset <= N
    asm.sub(3, 3, 2)  # J_t
    asm.cmp(3, 15)
    asm.csel(15, 3, 15, "hi")
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_jmax_loop")
    # Terminal offset check: [x0] now points at market_offsets[T]
    asm.ldr(2, 0, 0)
    asm.cmp(2, 10)
    asm.b_cond("ne", "_bad_input")
    asm.mov(23, 15)  # x23 = J_max (>= 1)

    # Overflow-checked arena size computation -> x25
    # ST_SIZE (512) + A(J_max*I*8) + 3*(I*8) + 6*((J_max+4)*8) + (N+4)*8 + (M+8)*8 + (2*S+2*N)*8 + 8192
    asm.movz(25, 8192)
    asm.mov(0, 23)
    asm.mov(1, 11)
    asm.bl("_checked_mul")
    asm.movz(1, 8)
    asm.bl("_checked_mul")
    asm.adds(25, 25, 0)
    asm.b_cond("cs", "_bad_input")

    # + 4 * I * 8
    asm.mov(0, 11)
    asm.movz(1, 32)
    asm.bl("_checked_mul")
    asm.adds(25, 25, 0)
    asm.b_cond("cs", "_bad_input")

    # + 8 * J_max * 8
    asm.mov(0, 23)
    asm.movz(1, 64)
    asm.bl("_checked_mul")
    asm.adds(25, 25, 0)
    asm.b_cond("cs", "_bad_input")

    # + 4 * N * 8 (delta_all + delta_out + shares_out)
    asm.mov(0, 10)
    asm.movz(1, 32)
    asm.bl("_checked_mul")
    asm.adds(25, 25, 0)
    asm.b_cond("cs", "_bad_input")

    # + 2 * S * 8 (Q_out + iters_out)
    asm.mov(0, 14)
    asm.movz(1, 16)
    asm.bl("_checked_mul")
    asm.adds(25, 25, 0)
    asm.b_cond("cs", "_bad_input")

    # + M * 8
    asm.mov(0, 13)
    asm.movz(1, 8)
    asm.bl("_checked_mul")
    asm.adds(25, 25, 0)
    asm.b_cond("cs", "_bad_input")

    # SYS_mmap anonymous RW arena -> x28 = STATE base
    asm.mov(1, 25)  # len
    asm.movz(0, 0)  # addr = NULL
    asm.movz(2, PROT_READ | PROT_WRITE)
    asm.movz(3, MAP_PRIVATE | MAP_ANON)
    asm.movn(4, 0)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    asm.b_cond("cc", "_arena_ok")
    emit_exit(asm, 6)

    asm.label("_bad_input")
    emit_exit(asm, 3)

    asm.label("_arena_ok")
    asm.mov(28, 0)  # x28 = STATE struct base!

    # Store basic metadata into STATE[x28]
    asm.str(19, 28, ST_ARGV1)
    asm.str(20, 28, ST_ARGV2)
    asm.str(21, 28, ST_BASE)
    asm.str(22, 28, ST_FSIZE)
    asm.str(23, 28, ST_JMAX)

    # Copy header fields [8..72] into STATE[ST_T..ST_TOL]
    for idx, st_off in enumerate((ST_T, ST_N, ST_I, ST_K, ST_M, ST_S, ST_MAX_ITERS, ST_TOL)):
        asm.ldr(0, 21, 8 + idx * 8)
        asm.str(0, 28, st_off)

    # Parse 16-byte-aligned input section pointers into STATE (already bounds-verified!)
    def _advance_in(store_st: int, count_fn) -> None:
        asm.add(1, 21, 0)
        asm.str(1, 28, store_st)
        count_fn()  # sets x2 = nbytes
        asm.add(0, 0, 2)
        asm.add_imm(0, 0, 15)
        asm.movn(3, 15)
        asm.and_reg(0, 0, 3)

    asm.movz(0, 80)
    _advance_in(ST_OFFS, lambda: (asm.ldr(2, 28, ST_T), asm.add_imm(2, 2, 1), asm.lsl_imm(2, 2, 3)))
    _advance_in(ST_SOBS, lambda: (asm.ldr(2, 28, ST_N), asm.lsl_imm(2, 2, 3)))
    _advance_in(ST_LOGSOBS, lambda: (asm.ldr(2, 28, ST_N), asm.lsl_imm(2, 2, 3)))
    _advance_in(ST_DINIT, lambda: (asm.ldr(2, 28, ST_N), asm.lsl_imm(2, 2, 3)))
    _advance_in(
        ST_X2,
        lambda: (asm.ldr(2, 28, ST_N), asm.ldr(3, 28, ST_K), asm.mul(2, 2, 3), asm.lsl_imm(2, 2, 3)),
    )
    _advance_in(
        ST_V,
        lambda: (
            asm.ldr(2, 28, ST_T),
            asm.ldr(3, 28, ST_K),
            asm.mul(2, 2, 3),
            asm.ldr(3, 28, ST_I),
            asm.mul(2, 2, 3),
            asm.lsl_imm(2, 2, 3),
        ),
    )
    _advance_in(
        ST_WAG,
        lambda: (asm.ldr(2, 28, ST_T), asm.ldr(3, 28, ST_I), asm.mul(2, 2, 3), asm.lsl_imm(2, 2, 3)),
    )
    _advance_in(
        ST_MIV,
        lambda: (asm.ldr(2, 28, ST_M), asm.ldr(3, 28, ST_N), asm.mul(2, 2, 3), asm.lsl_imm(2, 2, 3)),
    )
    _advance_in(
        ST_WGMM,
        lambda: (asm.ldr(2, 28, ST_M), asm.mul(2, 2, 2), asm.lsl_imm(2, 2, 3)),
    )
    asm.add(1, 21, 0)
    asm.str(1, 28, ST_THETAS)

    # Carve 64-byte-aligned scratch buffers from arena starting at x28 + ST_SIZE
    asm.add_imm(0, 28, ST_SIZE)

    def _carve(store_st: int, size_fn) -> None:
        asm.str(0, 28, store_st)
        size_fn()  # puts byte len in x2
        asm.add(0, 0, 2)
        asm.add_imm(0, 0, 63)
        asm.movn(3, 63)
        asm.and_reg(0, 0, 3)

    _carve(
        ST_A,
        lambda: (asm.ldr(2, 28, ST_JMAX), asm.ldr(3, 28, ST_I), asm.mul(2, 2, 3), asm.lsl_imm(2, 2, 3)),
    )
    for st_off in (ST_CCOL, ST_BVEC, ST_DVEC):
        _carve(st_off, lambda: (asm.ldr(2, 28, ST_I), asm.lsl_imm(2, 2, 3)))
    for st_off in (ST_XVEC, ST_DCUR, ST_D1, ST_D2, ST_DTRY, ST_DNEW):
        _carve(st_off, lambda: (asm.ldr(2, 28, ST_JMAX), asm.add_imm(2, 2, 4), asm.lsl_imm(2, 2, 3)))
    _carve(ST_DALL, lambda: (asm.ldr(2, 28, ST_N), asm.add_imm(2, 2, 4), asm.lsl_imm(2, 2, 3)))
    _carve(ST_GVEC, lambda: (asm.ldr(2, 28, ST_M), asm.add_imm(2, 2, 8), asm.lsl_imm(2, 2, 3)))

    # Output buffer: Q_out[S], delta_out[N], shares_out[N], iters_out[S]
    asm.str(0, 28, ST_OUTBUF)
    asm.str(0, 28, ST_QOUT)
    asm.ldr(1, 28, ST_S)
    asm.ldr(2, 28, ST_N)
    asm.lsl_imm(3, 1, 3)  # S * 8
    asm.add(4, 0, 3)
    asm.str(4, 28, ST_DOUT)
    asm.lsl_imm(5, 2, 3)  # N * 8
    asm.add(4, 4, 5)
    asm.str(4, 28, ST_SHOUT)
    asm.add(4, 4, 5)
    asm.str(4, 28, ST_ITOUT)
    asm.add(4, 4, 3)
    asm.sub(4, 4, 0)  # total out_bytes = (2*S + 2*N) * 8
    asm.str(4, 28, ST_OUTBYTES)

    # =====================================================================
    # START MONOTONIC COMPUTE TIMER (`isb; mrs cntvct_el0`)
    # =====================================================================
    asm.movz(0, 0)
    asm.str(0, 28, ST_TOTEVALS)
    asm.str(0, 28, ST_UNCONV)
    asm.isb()
    asm.mrs_cntvct(0)
    asm.str(0, 28, ST_TSTART)

    # =====================================================================
    # OUTER SWEEP LOOP: s = 0 .. S - 1
    # =====================================================================
    asm.movz(0, 0)
    asm.str(0, 28, ST_CUR_S)

    asm.label("_sweep_loop")
    asm.ldr(19, 28, ST_CUR_S)
    asm.ldr(0, 28, ST_S)
    asm.cmp(19, 0)
    asm.b_cond("hs", "_sweep_done")

    asm.movz(0, 0)
    asm.str(0, 28, ST_CUR_SEVALS)
    asm.str(0, 28, ST_CUR_T)

    # =====================================================================
    # MARKET LOOP: t = 0 .. T - 1
    # =====================================================================
    asm.label("_market_loop")
    asm.ldr(20, 28, ST_CUR_T)
    asm.ldr(0, 28, ST_T)
    asm.cmp(20, 0)
    asm.b_cond("hs", "_markets_done")

    # a = market_offsets[t], J = market_offsets[t+1] - a
    asm.ldr(1, 28, ST_OFFS)
    asm.ldr_reg_lsl3(21, 1, 20)  # x21 = a
    asm.add_imm(2, 20, 1)
    asm.ldr_reg_lsl3(22, 1, 2)
    asm.sub(22, 22, 21)  # x22 = J
    asm.str(21, 28, ST_CUR_AOFF)
    asm.str(22, 28, ST_CUR_J)

    asm.ldr(0, 28, ST_I)  # I
    asm.mul(1, 20, 0)
    asm.ldr(2, 28, ST_WAG)
    asm.add(2, 2, 1, shift_lsl=3)
    asm.str(2, 28, ST_CUR_WT)

    asm.ldr(2, 28, ST_LOGSOBS)
    asm.add(2, 2, 21, shift_lsl=3)
    asm.str(2, 28, ST_CUR_LOGS)

    # -----------------------------------------------------------------
    # STEP 1: Precompute mu[j, i] in A, c_col[i] = max(0, max_j mu),
    #         b_vec[i] = exp(-c_col[i]), A[j, i] = exp(mu[j, i] - c_col[i])
    # -----------------------------------------------------------------
    asm.ldr(0, 28, ST_CCOL)
    asm.ldr(1, 28, ST_I)
    asm.lsr_imm(1, 1, 3)
    asm.eor_v16b(0, 0, 0)
    asm.label("_zero_ccol")
    asm.stp_q_post(0, 0, 0, 32)
    asm.stp_q_post(0, 0, 0, 32)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_zero_ccol")

    asm.ldr(0, 28, ST_CUR_S)
    asm.ldr(1, 28, ST_K)  # K
    asm.mul(2, 0, 1)
    asm.ldr(23, 28, ST_THETAS)
    asm.add(23, 23, 2, shift_lsl=3)

    asm.mul(2, 21, 1)
    asm.ldr(24, 28, ST_X2)
    asm.add(24, 24, 2, shift_lsl=3)

    asm.ldr(3, 28, ST_I)  # I
    asm.mul(2, 20, 1)  # t * K
    asm.mul(2, 2, 3)  # t * K * I
    asm.ldr(25, 28, ST_V)
    asm.add(25, 25, 2, shift_lsl=3)

    asm.ldr(26, 28, ST_A)
    asm.mov(27, 22)  # J
    asm.lsl_imm(15, 3, 3)  # x15 = I * 8 bytes

    asm.label("_mu_j_loop")
    asm.ldr_d(0, 23, 0)
    asm.ldr_d(1, 24, 0)
    asm.fmul_d(16, 0, 1)
    asm.dup_2d_elem0(16, 16)

    asm.mov(4, 25)  # ptr_V0
    asm.mov(5, 26)  # ptr_Aj
    asm.ldr(6, 28, ST_I)
    asm.lsr_imm(6, 6, 3)  # I / 8
    asm.label("_mu_k0_loop")
    asm.ldp_q_post(0, 1, 4, 32)
    asm.ldp_q_post(2, 3, 4, 32)
    asm.fmul_2d(0, 0, 16)
    asm.fmul_2d(1, 1, 16)
    asm.fmul_2d(2, 2, 16)
    asm.fmul_2d(3, 3, 16)
    asm.stp_q_post(0, 1, 5, 32)
    asm.stp_q_post(2, 3, 5, 32)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_mu_k0_loop")

    asm.movz(7, 1)  # k = 1
    asm.ldr(8, 28, ST_K)
    asm.add(9, 25, 15)  # ptr_Vk
    asm.label("_mu_k_loop")
    asm.cmp(7, 8)
    asm.b_cond("hs", "_mu_k_done")
    asm.ldr_d_reg_lsl3(0, 23, 7)
    asm.ldr_d_reg_lsl3(1, 24, 7)
    asm.fmul_d(16, 0, 1)
    asm.fcmp_d_zero(16)
    asm.b_cond("eq", "_mu_k_next")
    asm.dup_2d_elem0(16, 16)

    asm.mov(4, 9)  # ptr_Vk
    asm.mov(5, 26)  # ptr_Aj
    asm.ldr(6, 28, ST_I)
    asm.lsr_imm(6, 6, 3)
    asm.label("_mu_k_inner")
    asm.ldp_q(0, 1, 5, 0)
    asm.ldp_q(2, 3, 5, 32)
    asm.ldp_q_post(4, 5, 4, 32)
    asm.ldp_q_post(6, 7, 4, 32)
    asm.fmla_2d(0, 4, 16)
    asm.fmla_2d(1, 5, 16)
    asm.fmla_2d(2, 6, 16)
    asm.fmla_2d(3, 7, 16)
    asm.stp_q_post(0, 1, 5, 32)
    asm.stp_q_post(2, 3, 5, 32)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_mu_k_inner")

    asm.label("_mu_k_next")
    asm.add_imm(7, 7, 1)
    asm.add(9, 9, 15)
    asm.b("_mu_k_loop")

    asm.label("_mu_k_done")
    # Update c_col[i] = fmax(c_col[i], Aj[i]) (NaN-propagating `fmax.2d`!)
    asm.mov(4, 26)
    asm.ldr(5, 28, ST_CCOL)
    asm.ldr(6, 28, ST_I)
    asm.lsr_imm(6, 6, 3)
    asm.label("_mu_cmax_loop")
    asm.ldp_q_post(0, 1, 4, 32)
    asm.ldp_q_post(2, 3, 4, 32)
    asm.ldp_q(4, 5, 5, 0)
    asm.ldp_q(6, 7, 5, 32)
    asm.fmax_2d(4, 4, 0)
    asm.fmax_2d(5, 5, 1)
    asm.fmax_2d(6, 6, 2)
    asm.fmax_2d(7, 7, 3)
    asm.stp_q_post(4, 5, 5, 32)
    asm.stp_q_post(6, 7, 5, 32)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_mu_cmax_loop")

    asm.ldr(8, 28, ST_K)
    asm.add(24, 24, 8, shift_lsl=3)
    asm.add(26, 26, 15)
    asm.subs_imm(27, 27, 1)
    asm.b_cond("ne", "_mu_j_loop")

    # Preload exp constants into v14..v31 ONCE for BOTH b_vec and A!
    _load_exp_const_regs(asm)

    # b_vec[i] = exp(-c_col[i])
    asm.ldr(10, 28, ST_CCOL)
    asm.ldr(11, 28, ST_BVEC)
    asm.ldr(12, 28, ST_I)
    asm.lsr_imm(12, 12, 2)  # I / 4
    asm.label("_exp_b_loop")
    asm.ldp_q_post(0, 1, 10, 32)
    asm.fneg_2d(0, 0)
    asm.fneg_2d(1, 1)
    _emit_inline_exp_4d(asm)
    asm.stp_q_post(0, 1, 11, 32)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_exp_b_loop")

    # A[j, i] = exp(A[j, i] - c_col[i])
    asm.ldr(11, 28, ST_A)
    asm.mov(13, 22)  # J
    asm.label("_exp_A_j_loop")
    asm.ldr(10, 28, ST_CCOL)
    asm.ldr(12, 28, ST_I)
    asm.lsr_imm(12, 12, 2)  # I / 4
    asm.label("_exp_A_i_loop")
    asm.ldp_q(0, 1, 11, 0)
    asm.ldp_q_post(2, 3, 10, 32)
    asm.fsub_2d(0, 0, 2)
    asm.fsub_2d(1, 1, 3)
    _emit_inline_exp_4d(asm)
    asm.stp_q_post(0, 1, 11, 32)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_exp_A_i_loop")
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", "_exp_A_j_loop")

    # -----------------------------------------------------------------
    # STEP 2: NaN-Safe Varadhan-Roland (2008) SQUAREM-3 Contraction Loop
    # -----------------------------------------------------------------
    asm.ldr(0, 28, ST_DCUR)
    asm.ldr(1, 28, ST_DINIT)
    asm.add(1, 1, 21, shift_lsl=3)
    asm.mov(2, 22)
    asm.bl("_copy_f64")

    asm.movz(0, 0)
    asm.str(0, 28, ST_CUR_MEVALS)
    asm.ldr(23, 28, ST_MAX_ITERS)  # x23 = remaining SQUAREM iters
    asm.ldr_d(8, 28, ST_TOL)  # d8 = tol (finite, >= 0)

    asm.label("_sq_loop")
    asm.cbz(23, "_sq_unconverged")

    # d1 = F(d_cur)
    asm.ldr(0, 28, ST_DCUR)
    asm.ldr(1, 28, ST_D1)
    asm.movz(2, 0)
    asm.bl("_blp_contract")  # d0 = diff1 (NaN if any non-finite)
    asm.ldr(1, 28, ST_CUR_MEVALS)
    asm.add_imm(1, 1, 1)
    asm.str(1, 28, ST_CUR_MEVALS)
    # ARM64 IEEE FCMP: HI = (> tol OR NaN); only finite <= tol falls through!
    asm.fcmp_d(0, 8)
    asm.b_cond("hi", "_sq_step2")
    asm.ldr(0, 28, ST_DCUR)
    asm.ldr(1, 28, ST_D1)
    asm.mov(2, 22)
    asm.bl("_copy_f64")
    asm.b("_sq_done")

    asm.label("_sq_step2")
    # d2 = F(d1)
    asm.ldr(0, 28, ST_D1)
    asm.ldr(1, 28, ST_D2)
    asm.movz(2, 0)
    asm.bl("_blp_contract")  # d0 = diff2
    asm.ldr(1, 28, ST_CUR_MEVALS)
    asm.add_imm(1, 1, 1)
    asm.str(1, 28, ST_CUR_MEVALS)
    asm.fcmp_d(0, 8)
    asm.b_cond("hi", "_sq_accel")
    asm.ldr(0, 28, ST_DCUR)
    asm.ldr(1, 28, ST_D2)
    asm.mov(2, 22)
    asm.bl("_copy_f64")
    asm.b("_sq_done")

    asm.label("_sq_accel")
    # Compute rr = sum (d1 - d_cur)^2, vv = sum ((d2 - d1) - (d1 - d_cur))^2 via NEON
    asm.ldr(0, 28, ST_DCUR)
    asm.ldr(1, 28, ST_D1)
    asm.ldr(2, 28, ST_D2)
    asm.eor_v16b(16, 16, 16)
    asm.eor_v16b(17, 17, 17)
    asm.lsr_imm(3, 22, 1)  # J // 2
    asm.cbz(3, "_sq_norm_tail")
    asm.label("_sq_norm_loop")
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q_post(1, 1, 16)
    asm.ldr_q_post(2, 2, 16)
    asm.fsub_2d(3, 1, 0)
    asm.fsub_2d(4, 2, 1)
    asm.fsub_2d(4, 4, 3)
    asm.fmla_2d(16, 3, 3)
    asm.fmla_2d(17, 4, 4)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_sq_norm_loop")

    asm.label("_sq_norm_tail")
    asm.faddp_d(16, 16)  # d16 = rr
    asm.faddp_d(17, 17)  # d17 = vv
    asm.tbz(22, 0, "_sq_norm_done")
    asm.ldr_d(0, 0, 0)
    asm.ldr_d(1, 1, 0)
    asm.ldr_d(2, 2, 0)
    asm.fsub_d(3, 1, 0)
    asm.fsub_d(4, 2, 1)
    asm.fsub_d(4, 4, 3)
    asm.fmadd_d(16, 3, 3, 16)
    asm.fmadd_d(17, 4, 4, 17)

    asm.label("_sq_norm_done")
    # If rr is NaN or vv <= 1e-30 (or NaN): fallback d_cur = d2
    asm.fcmp_d(16, 16)
    asm.b_cond("vs", "_sq_fallback_d2")
    asm.ldr_d_lit(0, "k_vv_min")
    asm.fcmp_d(17, 0)
    asm.b_cond("le", "_sq_fallback_d2")  # LE holds for <= 1e-30 AND Unordered (NaN)

    # alpha = -sqrt(rr / vv), clamped to [-64.0, -1.0] (NaN-checked)
    asm.fdiv_d(0, 16, 17)
    asm.fsqrt_d(0, 0)
    asm.fneg_d(0, 0)
    asm.fcmp_d(0, 0)
    asm.b_cond("vs", "_sq_fallback_d2")
    asm.ldr_d_lit(1, "k_neg1")
    asm.ldr_d_lit(2, "k_neg64")
    asm.fmin_d(0, 0, 1)
    asm.fmax_d(0, 0, 2)

    asm.ldr_d_lit(1, "k_neg2")
    asm.fmul_d(16, 0, 1)  # m2a
    asm.fmul_d(17, 0, 0)  # a2
    asm.dup_2d_elem0(16, 16)
    asm.dup_2d_elem0(17, 17)

    # d_try = d_cur + m2a * r + a2 * v (NEON)
    asm.ldr(0, 28, ST_DCUR)
    asm.ldr(1, 28, ST_D1)
    asm.ldr(2, 28, ST_D2)
    asm.ldr(4, 28, ST_DTRY)
    asm.add_imm(3, 22, 1)
    asm.lsr_imm(3, 3, 1)
    asm.label("_sq_try_loop")
    asm.ldr_q_post(0, 0, 16)
    asm.ldr_q_post(1, 1, 16)
    asm.ldr_q_post(2, 2, 16)
    asm.fsub_2d(3, 1, 0)
    asm.fsub_2d(4, 2, 1)
    asm.fsub_2d(4, 4, 3)
    asm.fmla_2d(0, 3, 16)
    asm.fmla_2d(0, 4, 17)
    asm.str_q_post(0, 4, 16)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_sq_try_loop")

    # Stabilization step: d_new = F(d_try)
    asm.ldr(0, 28, ST_DTRY)
    asm.ldr(1, 28, ST_DNEW)
    asm.movz(2, 0)
    asm.bl("_blp_contract")  # d0 = diff_new
    asm.fmov_d(9, 0)  # save diff_new in d9
    asm.ldr(1, 28, ST_CUR_MEVALS)
    asm.add_imm(1, 1, 1)
    asm.str(1, 28, ST_CUR_MEVALS)

    # Safeguard: require finite diff_new AND all |d_new[j]| < 100.0 (NaN fails!)
    asm.fmov_x_d(0, 9)
    asm.ubfx(0, 0, 52, 11)
    asm.movz(1, 0x7FF)
    asm.cmp(0, 1)
    asm.b_cond("eq", "_sq_fallback_d2")

    asm.ldr(0, 28, ST_DNEW)
    asm.mov(1, 22)
    asm.ldr_d_lit(2, "k_bound100")
    asm.label("_sq_chk_loop")
    asm.ldr_d_post(3, 0, 8)
    asm.fabs_d(3, 3)
    asm.fcmp_d(3, 2)
    asm.b_cond("hs", "_sq_fallback_d2")  # HS = >= 100.0 OR Unordered (NaN)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_sq_chk_loop")

    # Accept d_new -> d_cur
    asm.ldr(0, 28, ST_DCUR)
    asm.ldr(1, 28, ST_DNEW)
    asm.mov(2, 22)
    asm.bl("_copy_f64")
    # LS = ordered <= tol (false on > tol AND false on NaN!)
    asm.fcmp_d(9, 8)
    asm.b_cond("ls", "_sq_done")
    asm.subs_imm(23, 23, 1)
    asm.b("_sq_loop")

    asm.label("_sq_fallback_d2")
    asm.ldr(0, 28, ST_DCUR)
    asm.ldr(1, 28, ST_D2)
    asm.mov(2, 22)
    asm.bl("_copy_f64")
    asm.subs_imm(23, 23, 1)
    asm.b("_sq_loop")

    asm.label("_sq_unconverged")
    asm.ldr(0, 28, ST_UNCONV)
    asm.add_imm(0, 0, 1)
    asm.str(0, 28, ST_UNCONV)

    asm.label("_sq_done")
    asm.ldr(0, 28, ST_DALL)
    asm.add(0, 0, 21, shift_lsl=3)
    asm.ldr(1, 28, ST_DCUR)
    asm.mov(2, 22)
    asm.bl("_copy_f64")

    # If s == 0: copy d_cur -> delta_out[a..a+J] and compute implied shares -> shares_out[a..a+J]
    asm.ldr(0, 28, ST_CUR_S)
    asm.cbnz(0, "_market_next")
    asm.ldr(0, 28, ST_DOUT)
    asm.add(0, 0, 21, shift_lsl=3)
    asm.ldr(1, 28, ST_DCUR)
    asm.mov(2, 22)
    asm.bl("_copy_f64")

    asm.ldr(0, 28, ST_DCUR)
    asm.ldr(1, 28, ST_D1)
    asm.ldr(2, 28, ST_SHOUT)
    asm.add(2, 2, 21, shift_lsl=3)
    asm.bl("_blp_contract")

    asm.label("_market_next")
    asm.ldr(0, 28, ST_CUR_SEVALS)
    asm.ldr(1, 28, ST_CUR_MEVALS)
    asm.add(0, 0, 1)
    asm.str(0, 28, ST_CUR_SEVALS)

    asm.add_imm(20, 20, 1)
    asm.str(20, 28, ST_CUR_T)
    asm.b("_market_loop")

    # -----------------------------------------------------------------
    # STEP 3: Concentrated BLP 1-step GMM Objective Q = g^T W_gmm g
    # -----------------------------------------------------------------
    asm.label("_markets_done")
    asm.ldr_d_lit(16, "k_zero")  # d16 = Q = 0.0
    asm.ldr(20, 28, ST_M)  # x20 = M
    asm.cbz(20, "_gmm_store")

    asm.ldr(21, 28, ST_N)  # N
    asm.ldr(22, 28, ST_MIV)  # M_iv row ptr
    asm.ldr(23, 28, ST_DALL)  # delta_all
    asm.ldr(24, 28, ST_GVEC)  # g_vec
    asm.movz(25, 0)  # m = 0

    asm.label("_gmm_g_loop")
    asm.cmp(25, 20)
    asm.b_cond("hs", "_gmm_quad")
    asm.eor_v16b(0, 0, 0)
    asm.eor_v16b(1, 1, 1)
    asm.mov(0, 22)
    asm.mov(1, 23)
    asm.lsr_imm(2, 21, 2)  # N // 4
    asm.cbz(2, "_gmm_g_rem")
    asm.label("_gmm_g_inner4")
    asm.ldp_q_post(2, 3, 0, 32)
    asm.ldp_q_post(4, 5, 1, 32)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_gmm_g_inner4")

    asm.label("_gmm_g_rem")
    asm.fadd_2d(0, 0, 1)
    asm.faddp_d(0, 0)
    asm.movz(3, 3)
    asm.and_reg(2, 21, 3)  # N & 3
    asm.cbz(2, "_gmm_g_store")
    asm.label("_gmm_g_tail")
    asm.ldr_d_post(2, 0, 8)
    asm.ldr_d_post(3, 1, 8)
    asm.fmadd_d(0, 2, 3, 0)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_gmm_g_tail")

    asm.label("_gmm_g_store")
    asm.str_d_reg_lsl3(0, 24, 25)
    asm.add(22, 22, 21, shift_lsl=3)
    asm.add_imm(25, 25, 1)
    asm.b("_gmm_g_loop")

    asm.label("_gmm_quad")
    asm.ldr(22, 28, ST_WGMM)
    asm.movz(25, 0)
    asm.label("_gmm_q_m1")
    asm.cmp(25, 20)
    asm.b_cond("hs", "_gmm_store")
    asm.ldr_d_lit(0, "k_zero")
    asm.movz(26, 0)
    asm.label("_gmm_q_m2")
    asm.cmp(26, 20)
    asm.b_cond("hs", "_gmm_q_m1_end")
    asm.ldr_d_reg_lsl3(1, 22, 26)
    asm.ldr_d_reg_lsl3(2, 24, 26)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(26, 26, 1)
    asm.b("_gmm_q_m2")
    asm.label("_gmm_q_m1_end")
    asm.ldr_d_reg_lsl3(1, 24, 25)
    asm.fmadd_d(16, 1, 0, 16)
    asm.add(22, 22, 20, shift_lsl=3)
    asm.add_imm(25, 25, 1)
    asm.b("_gmm_q_m1")

    asm.label("_gmm_store")
    asm.ldr(19, 28, ST_CUR_S)
    asm.ldr(0, 28, ST_QOUT)
    asm.str_d_reg_lsl3(16, 0, 19)
    asm.ldr(1, 28, ST_CUR_SEVALS)
    asm.ldr(0, 28, ST_ITOUT)
    asm.str_reg_lsl3(1, 0, 19)
    asm.ldr(2, 28, ST_TOTEVALS)
    asm.add(2, 2, 1)
    asm.str(2, 28, ST_TOTEVALS)

    asm.add_imm(19, 19, 1)
    asm.str(19, 28, ST_CUR_S)
    asm.b("_sweep_loop")

    # =====================================================================
    # STOP MONOTONIC TIMER & WRITE OUTPUT FILE
    # =====================================================================
    asm.label("_sweep_done")
    asm.isb()
    asm.mrs_cntvct(0)
    asm.str(0, 28, ST_TEND)
    asm.mrs_cntfrq(1)
    asm.str(1, 28, ST_FREQ)

    asm.ldr(0, 28, ST_ARGV2)
    asm.ldr(1, 28, ST_OUTBUF)
    asm.ldr(2, 28, ST_OUTBYTES)
    asm.bl("_write_file")

    # Compute Q_min -> d8, max_share_err -> d9 (NaN-propagating `fmin` / `fmax`!)
    asm.ldr(0, 28, ST_QOUT)
    asm.ldr_d(8, 0, 0)
    asm.ldr(1, 28, ST_S)
    asm.movz(2, 1)
    asm.label("_qmin_loop")
    asm.cmp(2, 1)
    asm.b_cond("hs", "_qmin_done")
    asm.ldr_d_reg_lsl3(3, 0, 2)
    asm.fmin_d(8, 8, 3)
    asm.add_imm(2, 2, 1)
    asm.b("_qmin_loop")
    asm.label("_qmin_done")

    asm.ldr_d_lit(9, "k_zero")
    asm.ldr(0, 28, ST_SHOUT)
    asm.ldr(1, 28, ST_SOBS)
    asm.ldr(2, 28, ST_N)
    asm.label("_sherr_loop")
    asm.ldr_d_post(3, 0, 8)
    asm.ldr_d_post(4, 1, 8)
    asm.fsub_d(3, 3, 4)
    asm.fabs_d(3, 3)
    asm.fmax_d(9, 9, 3)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_sherr_loop")

    # =====================================================================
    # PRINT 17-DIGIT FP64 SUMMARY + CONVERGENCE STATUS + TIMING TO STDOUT
    # =====================================================================
    emit_write_literal(asm, "s_hdr", b"engine=arm64_neon\nS=")
    asm.ldr(0, 28, ST_S)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_n", b" N=")
    asm.ldr(0, 28, ST_N)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_t", b" T=")
    asm.ldr(0, 28, ST_T)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_i", b" I=")
    asm.ldr(0, 28, ST_I)
    asm.bl("_print_u64")

    emit_write_literal(asm, "s_q0", b"\nQ0=")
    asm.ldr(0, 28, ST_QOUT)
    asm.ldr_d(0, 0, 0)
    asm.bl("_print_f64_17")

    emit_write_literal(asm, "s_qmin", b"\nQ_min=")
    asm.fmov_d(0, 8)
    asm.bl("_print_f64_17")

    emit_write_literal(asm, "s_d0", b"\ndelta_0=")
    asm.ldr(0, 28, ST_DOUT)
    asm.ldr_d(0, 0, 0)
    asm.bl("_print_f64_17")

    emit_write_literal(asm, "s_dl", b"\ndelta_last=")
    asm.ldr(0, 28, ST_DOUT)
    asm.ldr(1, 28, ST_N)
    asm.sub_imm(1, 1, 1)
    asm.ldr_d_reg_lsl3(0, 0, 1)
    asm.bl("_print_f64_17")

    emit_write_literal(asm, "s_sh", b"\nmax_share_err=")
    asm.fmov_d(0, 9)
    asm.bl("_print_f64_17")

    emit_write_literal(asm, "s_ev", b"\ntotal_evals=")
    asm.ldr(0, 28, ST_TOTEVALS)
    asm.bl("_print_u64")

    emit_write_literal(asm, "s_unconv", b"\nunconverged_markets=")
    asm.ldr(0, 28, ST_UNCONV)
    asm.bl("_print_u64")

    emit_write_literal(asm, "s_conv", b"\nconverged=")
    asm.ldr(1, 28, ST_UNCONV)
    asm.cmp_imm(1, 0)
    asm.cset(0, "eq")
    asm.bl("_print_u64")

    emit_write_literal(asm, "s_tk", b"\ncompute_ticks=")
    asm.ldr(0, 28, ST_TEND)
    asm.ldr(1, 28, ST_TSTART)
    asm.sub(19, 0, 1)
    asm.mov(0, 19)
    asm.bl("_print_u64")

    emit_write_literal(asm, "s_fq", b"\ncntfrq_hz=")
    asm.ldr(20, 28, ST_FREQ)
    asm.mov(0, 20)
    asm.bl("_print_u64")

    emit_write_literal(asm, "s_ms", b"\ncompute_ms=")
    asm.ucvtf_d_x(0, 19)
    asm.ucvtf_d_x(1, 20)
    asm.ldr_d_lit(2, "k_1000")
    asm.fmul_d(0, 0, 2)
    asm.fdiv_d(0, 0, 1)
    asm.bl("_print_f64_17")
    emit_write_literal(asm, "s_nl", b"\n")

    emit_exit(asm, 0)

    # =====================================================================
    # SUBROUTINES
    # =====================================================================
    _emit_checked_mul_subroutine(asm)
    _emit_log_d_subroutine(asm)
    _emit_contract_step_subroutine(asm)
    _emit_memcpy_f64_subroutine(asm)
    _emit_print_f64_17_subroutine(asm)
    emit_print_u64_subroutine(asm, "_print_u64")
    emit_open_lseek_mmap_ro_subroutine(asm, "_open_mmap_ro")
    emit_write_file_subroutine(asm, "_write_file")

    raw_bytes, code_len = asm.assemble()
    return emit_macho_arm64(raw_bytes, code_len, out_path, identifier="blp_arm64")


def main() -> None:
    root = pathlib.Path(__file__).resolve().parent.parent
    info = build_blp_binary(root / "dist" / "blp_arm64")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
