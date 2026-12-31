"""Pure raw Apple Silicon ARM64 + 128-bit NEON Mach-O kernel emitter for sensemakr-silicon.

Emits a standalone ad-hoc SHA-256 signed macOS ARM64 Mach-O executable (`build/silicon_sensemakr`)
directly from Python stdlib: zero clang, zero as, zero ld, zero codesign, zero libc/libm.
All OS interaction uses direct XNU syscalls (`svc #0x80`).

Implements full SOTA OVB + IV + Oster sensitivity analysis on `SNMK0001` binary inputs:
  - Cinelli & Hazlett (2020 JRSS-B): OLS partial R^2, RV_q, RV_{q,alpha}, extreme confounding,
    informal & formal covariate benchmarking (Theorem 2), and 2-wide NEON contour grids
  - Cinelli & Hazlett (2025 Biometrika, iv.sensemakr): 2SLS, first-stage F, reduced form,
    Anderson-Rubin sensitivity (AR RV_q, AR RV_{q,alpha}, AR CI, AR t-grid, 2SLS bounds grid)
  - Oster (2019 JBES): exact cubic identified-set beta*(R_max, delta), delta*, and beta_approx
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, XZR, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    SYS_MUNMAP,
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_write_file_subroutine,
)

MAGIC_IN = struct.unpack("<Q", b"SNMK0001")[0]
MAGIC_OUT = struct.unpack("<Q", b"SNMO0001")[0]

MAX_KX = 32
MAX_P = 35
MAX_MG = 101

# Input header offsets (relative to x20 = in_ptr)
IN_MAGIC = 0x00
IN_N = 0x08
IN_KX = 0x10
IN_KB = 0x18
IN_MG = 0x20
IN_HAS_IV = 0x28
IN_Q = 0x30
IN_TCRIT = 0x38
IN_KD = 0x40
IN_KY = 0x48
IN_OSTER_RMAX = 0x50
IN_OSTER_DELTA = 0x58
IN_TAU0 = 0x60
IN_GRID_MAX_R2 = 0x68
IN_HDR_SIZE = 128

# Output header offsets (relative to out_ptr)
OUT_MAGIC = 0x00
OUT_N = 0x08
OUT_KX = 0x10
OUT_KB = 0x18
OUT_MG = 0x20
OUT_HAS_IV = 0x28
OUT_DOF = 0x30
OUT_TICKS = 0x38
OUT_CNTFRQ = 0x40
OUT_IV_AR_BOUNDED = 0x48
OUT_OLS_EST = 0x50
OUT_OLS_SE = 0x58
OUT_OLS_T = 0x60
OUT_PARTIAL_R2 = 0x68
OUT_R2_FULL = 0x70
OUT_R2_SHORT = 0x78
OUT_BETA_SHORT = 0x80
OUT_R2_DX = 0x88
OUT_RV_Q = 0x90
OUT_RV_QA = 0x98
OUT_EXTREME_R2DZ = 0xA0
OUT_OSTER_RMAX_EFF = 0xA8
OUT_OSTER_DELTA_STAR = 0xB0
OUT_OSTER_BETA_STAR = 0xB8
OUT_OSTER_BETA_APPROX = 0xC0
OUT_IV_EST = 0xC8
OUT_IV_SE = 0xD0
OUT_IV_FS_F = 0xD8
OUT_IV_RF_EST = 0xE0
OUT_IV_RF_T = 0xE8
OUT_IV_RV_Q = 0xF0
OUT_IV_RV_QA = 0xF8
OUT_IV_AR_CI_LO = 0x100
OUT_IV_AR_CI_HI = 0x108
OUT_IV_EXT_R2WX = 0x110
OUT_RESERVED = 0x118
OUT_HDR_SIZE = 288

# Workspace state block (relative to x19 = ws_base, all < 0x1000 so direct ldr/str!)
WS_IN_PTR = 0x000
WS_IN_SIZE = 0x008
WS_OUT_PATH_PTR = 0x010
WS_WS_TOTAL_BYTES = 0x018
WS_OUT_PTR = 0x020
WS_OUT_BYTES = 0x028

WS_N = 0x030
WS_KX = 0x038
WS_KB = 0x040
WS_MG = 0x048
WS_HAS_IV = 0x050
WS_P_ALL = 0x058
WS_X_START = 0x060
WS_P_W = 0x068
WS_DOF = 0x070
WS_BENCH_PTR = 0x078

WS_Q = 0x080
WS_TCRIT = 0x088
WS_KD = 0x090
WS_KY = 0x098
WS_OSTER_RMAX = 0x0A0
WS_OSTER_DELTA = 0x0A8
WS_TAU0 = 0x0B0
WS_GRID_MAX_R2 = 0x0B8
WS_G_STEP = 0x0C0

WS_T0 = 0x0C8
WS_FREQ = 0x0D0

WS_TSS_Y = 0x0D8
WS_TSS_D = 0x0E0
WS_COV_YD = 0x0E8
WS_BETA_SHORT = 0x0F0
WS_R2_SHORT = 0x0F8

WS_RSS_OLS = 0x100
WS_OLS_EST = 0x108
WS_OLS_SE = 0x110
WS_OLS_T = 0x118
WS_PARTIAL_R2 = 0x120
WS_R2_FULL = 0x128
WS_RSS_DX = 0x130
WS_R2_DX = 0x138
WS_F_CRIT = 0x140
WS_RV_Q = 0x148
WS_RV_QA = 0x150
WS_EXTREME_R2DZ = 0x158

WS_SIGN_TAU = 0x160
WS_SE_SCALE_ADJ = 0x168
WS_BIAS_SCALE = 0x170

WS_OSTER_RMAX_EFF = 0x178
WS_OSTER_DELTA_STAR = 0x180
WS_OSTER_BETA_STAR = 0x188
WS_OSTER_BETA_APPROX = 0x190

WS_S_YY = 0x198
WS_S_YD = 0x1A0
WS_S_YW = 0x1A8
WS_S_DD = 0x1B0
WS_S_DW = 0x1B8
WS_S_WW = 0x1C0
WS_RSS_IV = 0x1C8
WS_G0 = 0x1D0
WS_SE0 = 0x1D8
WS_Q_NUM = 0x1E0
WS_Q_DET = 0x1E8
WS_SIGN_G0 = 0x1F0
WS_BIAS0_SCALE = 0x1F8
WS_SE0_SCALE_ADJ = 0x200
WS_DW2_W = 0x208
WS_YWDW_W = 0x210

# Small arrays in workspace (relative to x19, < 0x1000)
WS_COLS = 0x300  # 35 * 8 = 280 bytes
WS_WTY = 0x420  # 33 * 8 = 264 bytes
WS_BETA_OLS = 0x540  # 33 * 8 = 264 bytes
WS_XTD = 0x660  # 32 * 8 = 256 bytes
WS_DELTA_DX = 0x760  # 32 * 8 = 256 bytes
WS_S3X3 = 0x860  # 9 * 8 = 72 bytes

# Large scratchpad matrices in workspace (relative to x19)
OFF_G = 0x1000  # 35 * 35 * 8 = 9800 bytes
OFF_WTW_INV = 0x3800  # 33 * 33 * 8 = 8712 bytes
OFF_XTX_INV = 0x5C00  # 32 * 32 * 8 = 8192 bytes
OFF_AUG = 0x8000  # 33 * 66 * 8 = 17424 bytes
OFF_OUT_BUF = 0x10000

STATE = 19


def _ws_addr(asm: Arm64Asm, rd: int, off: int) -> None:
    hi = (off >> 12) & 0xFFF
    lo = off & 0xFFF
    if hi and lo:
        asm.add_imm(rd, STATE, hi, shift12=True)
        asm.add_imm(rd, rd, lo)
    elif hi:
        asm.add_imm(rd, STATE, hi, shift12=True)
    else:
        asm.add_imm(rd, STATE, lo)


def _check_finite_d(asm: Arm64Asm, dreg: int, tmp_x: int, exit_code: int) -> None:
    ok = f"_fin_{asm.pc_offset}"
    asm.fmov_x_d(tmp_x, dreg)
    asm.ubfx(tmp_x, tmp_x, 52, 11)
    asm.cmp_imm(tmp_x, 2047)
    asm.b_cond("ne", ok)
    emit_exit(asm, exit_code)
    asm.label(ok)


def _emit_rodata(asm: Arm64Asm) -> None:
    asm.add_f64_const("k_zero", 0.0)
    asm.add_f64_const("k_half", 0.5)
    asm.add_f64_const("k_one", 1.0)
    asm.add_f64_const("k_1p3", 1.3)
    asm.add_f64_const("k_two", 2.0)
    asm.add_f64_const("k_three", 3.0)
    asm.add_f64_const("k_four", 4.0)
    asm.add_f64_const("k_eps_piv", 1e-14)
    asm.add_f64_const("k_eps_clip", 1e-12)
    asm.add_f64_const("k_one_m_eps", 1.0 - 1e-12)
    asm.add_u64_const("k_qnan_u64", 0x7FF8000000000000)

    asm.add_f64x2_const("v_zero", 0.0, 0.0)
    asm.add_f64x2_const("v_one", 1.0, 1.0)
    asm.add_f64x2_const("v_step_idx", 0.0, 1.0)
    asm.add_f64x2_const("v_two", 2.0, 2.0)
    asm.add_u64x2_const("v_qnan_u64", 0x7FF8000000000000, 0x7FF8000000000000)


def _emit_sub_rv_from_f(asm: Arm64Asm) -> None:
    """Subroutine `_rv_from_f`: D0 = f_val -> D0 = 0.5 * (sqrt(f^4 + 4 f^2) - f^2) (or 0 if <= 0)."""
    asm.label("_rv_from_f")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_rv_pos")
    asm.ldr_d_lit(0, "k_zero")
    asm.ret()
    asm.label("_rv_pos")
    # Rationalized form avoids subtracting nearly equal squares.
    asm.fmul_d(1, 0, 0)
    asm.ldr_d_lit(2, "k_four")
    asm.fadd_d(1, 1, 2)
    asm.fsqrt_d(1, 1)
    asm.fadd_d(1, 1, 0)
    asm.fadd_d(0, 0, 0)
    asm.fdiv_d(0, 0, 1)
    asm.ret()


def _rv_alpha(asm: Arm64Asm, f: int, crit: int) -> None:
    """Nonbinding solution if f > crit and f * crit > 1."""
    label = f"_bind_{asm.pc_offset}"
    asm.fsub_d(0, f, crit)
    asm.bl("_rv_from_f")
    asm.fcmp_d(f, crit)
    asm.b_cond("le", label)
    asm.fmul_d(1, f, crit)
    asm.ldr_d_lit(2, "k_one")
    asm.fcmp_d(1, 2)
    asm.b_cond("le", label)
    asm.fmul_d(1, f, f)
    asm.fadd_d(2, 1, 2)
    asm.fmsub_d(1, crit, crit, 1)
    asm.fdiv_d(0, 1, 2)
    asm.label(label)


def _emit_sub_invert_matrix(asm: Arm64Asm) -> None:
    """Subroutine `_invert_matrix`: invert p x p matrix A -> inv via partial-pivoted Gauss-Jordan.

    Input: X0 = p, X1 = A_ptr, X2 = inv_ptr.
    Uses workspace AUG at STATE + OFF_AUG (2 * p stride). Exits with code 6 if singular.
    """
    asm.label("_invert_matrix")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)

    asm.mov(20, 0)  # x20 = p
    asm.mov(21, 1)  # x21 = A_ptr
    asm.mov(22, 2)  # x22 = inv_ptr
    _ws_addr(asm, 23, OFF_AUG)  # x23 = aug_ptr
    asm.lsl_imm(24, 20, 1)  # x24 = 2*p (stride)

    asm.ldr_d_lit(16, "k_zero")
    asm.ldr_d_lit(17, "k_one")

    # Initialize AUG = [A | I], check row_max > 0
    asm.movz(9, 0)  # i = 0
    asm.label("_inv_init_i")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_inv_elim_start")
    asm.fmov_d(4, 16)  # row_max = 0.0
    asm.movz(10, 0)  # j = 0
    asm.label("_inv_init_j")
    asm.cmp(10, 20)
    asm.b_cond("ge", "_inv_init_j_done")
    asm.mul(11, 9, 20)
    asm.add(11, 11, 10)
    asm.ldr_d_reg_lsl3(0, 21, 11)
    asm.fabs_d(1, 0)
    asm.fmax_d(4, 4, 1)

    asm.mul(12, 9, 24)
    asm.add(12, 12, 10)
    asm.str_d_reg_lsl3(0, 23, 12)  # aug[i][j] = A[i][j]

    asm.add(13, 12, 20)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_inv_set_one")
    asm.str_d_reg_lsl3(16, 23, 13)
    asm.b("_inv_next_j")
    asm.label("_inv_set_one")
    asm.str_d_reg_lsl3(17, 23, 13)
    asm.label("_inv_next_j")
    asm.add_imm(10, 10, 1)
    asm.b("_inv_init_j")

    asm.label("_inv_init_j_done")
    asm.fcmp_d_zero(4)
    asm.b_cond("gt", "_inv_next_i")
    emit_exit(asm, 6)
    asm.label("_inv_next_i")
    asm.add_imm(9, 9, 1)
    asm.b("_inv_init_i")

    # Gauss-Jordan elimination over col = 0..p-1
    asm.label("_inv_elim_start")
    asm.ldr_d_lit(18, "k_eps_piv")
    asm.movz(9, 0)  # x9 = col
    asm.label("_inv_col_loop")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_inv_copy_out")

    # Find pivot row >= col
    asm.mov(10, 9)  # piv = col
    asm.mul(11, 9, 24)
    asm.add(11, 11, 9)
    asm.ldr_d_reg_lsl3(4, 23, 11)
    asm.fabs_d(4, 4)  # max_v = |aug[col][col]|

    asm.add_imm(12, 9, 1)  # r = col + 1
    asm.label("_inv_piv_loop")
    asm.cmp(12, 20)
    asm.b_cond("ge", "_inv_piv_done")
    asm.mul(13, 12, 24)
    asm.add(13, 13, 9)
    asm.ldr_d_reg_lsl3(0, 23, 13)
    asm.fabs_d(0, 0)
    asm.fcmp_d(0, 4)
    asm.b_cond("le", "_inv_piv_next")
    asm.fmov_d(4, 0)
    asm.mov(10, 12)
    asm.label("_inv_piv_next")
    asm.add_imm(12, 12, 1)
    asm.b("_inv_piv_loop")

    asm.label("_inv_piv_done")
    asm.fcmp_d(4, 18)
    asm.b_cond("gt", "_inv_piv_ok")
    emit_exit(asm, 6)

    asm.label("_inv_piv_ok")
    asm.cmp(10, 9)
    asm.b_cond("eq", "_inv_scale_row")
    # Swap row col and row piv across 2*p
    asm.mul(11, 9, 24)
    asm.mul(12, 10, 24)
    asm.movz(13, 0)
    asm.label("_inv_swap_loop")
    asm.cmp(13, 24)
    asm.b_cond("ge", "_inv_scale_row")
    asm.add(14, 11, 13)
    asm.add(15, 12, 13)
    asm.ldr_d_reg_lsl3(0, 23, 14)
    asm.ldr_d_reg_lsl3(1, 23, 15)
    asm.str_d_reg_lsl3(1, 23, 14)
    asm.str_d_reg_lsl3(0, 23, 15)
    asm.add_imm(13, 13, 1)
    asm.b("_inv_swap_loop")

    asm.label("_inv_scale_row")
    asm.mul(11, 9, 24)
    asm.add(12, 11, 9)
    asm.ldr_d_reg_lsl3(0, 23, 12)
    asm.fdiv_d(5, 17, 0)  # d5 = 1.0 / aug[col][col]
    asm.movz(13, 0)
    asm.label("_inv_scale_loop")
    asm.cmp(13, 24)
    asm.b_cond("ge", "_inv_elim_rows")
    asm.add(14, 11, 13)
    asm.ldr_d_reg_lsl3(0, 23, 14)
    asm.fmul_d(0, 0, 5)
    asm.str_d_reg_lsl3(0, 23, 14)
    asm.add_imm(13, 13, 1)
    asm.b("_inv_scale_loop")

    asm.label("_inv_elim_rows")
    asm.movz(12, 0)  # r = 0
    asm.label("_inv_r_loop")
    asm.cmp(12, 20)
    asm.b_cond("ge", "_inv_next_col")
    asm.cmp(12, 9)
    asm.b_cond("eq", "_inv_next_r")
    asm.mul(13, 12, 24)
    asm.add(14, 13, 9)
    asm.ldr_d_reg_lsl3(5, 23, 14)  # factor = aug[r][col]
    asm.fcmp_d_zero(5)
    asm.b_cond("eq", "_inv_next_r")
    asm.movz(15, 0)  # j = 0
    asm.label("_inv_rj_loop")
    asm.cmp(15, 24)
    asm.b_cond("ge", "_inv_next_r")
    asm.add(25, 13, 15)
    asm.add(0, 11, 15)
    asm.ldr_d_reg_lsl3(0, 23, 0)  # aug[col][j]
    asm.ldr_d_reg_lsl3(1, 23, 25)  # aug[r][j]
    asm.fmsub_d(1, 5, 0, 1)  # aug[r][j] - factor * aug[col][j]
    asm.str_d_reg_lsl3(1, 23, 25)
    asm.add_imm(15, 15, 1)
    asm.b("_inv_rj_loop")

    asm.label("_inv_next_r")
    asm.add_imm(12, 12, 1)
    asm.b("_inv_r_loop")

    asm.label("_inv_next_col")
    asm.add_imm(9, 9, 1)
    asm.b("_inv_col_loop")

    # Copy right half of AUG into inv_ptr
    asm.label("_inv_copy_out")
    asm.movz(9, 0)
    asm.label("_inv_cp_i")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_inv_done")
    asm.movz(10, 0)
    asm.label("_inv_cp_j")
    asm.cmp(10, 20)
    asm.b_cond("ge", "_inv_cp_next_i")
    asm.mul(11, 9, 24)
    asm.add(11, 11, 20)
    asm.add(11, 11, 10)
    asm.ldr_d_reg_lsl3(0, 23, 11)
    asm.mul(12, 9, 20)
    asm.add(12, 12, 10)
    asm.str_d_reg_lsl3(0, 22, 12)
    asm.add_imm(10, 10, 1)
    asm.b("_inv_cp_j")
    asm.label("_inv_cp_next_i")
    asm.add_imm(9, 9, 1)
    asm.b("_inv_cp_i")

    asm.label("_inv_done")
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_sub_eval_and_bisect_cubic(asm: Arm64Asm) -> None:
    """Emit `_eval_cubic` and `_bisect_cubic` + `_solve_oster_cubic`.

    `_eval_cubic`: D0=c3, D1=c2, D2=c1, D3=c0, D4=b -> D5=f(b). Preserves D0..D4.
    `_bisect_cubic`: D8..D11=c3..c0, D6=lo, D7=hi -> D0=root.
    `_solve_oster_cubic`: reads Oster params from STATE, returns D0 = b_star.
    """
    asm.label("_eval_cubic")
    asm.fmadd_d(5, 0, 4, 1)  # c3*b + c2
    asm.fmadd_d(5, 5, 4, 2)  # *b + c1
    asm.fmadd_d(5, 5, 4, 3)  # *b + c0
    asm.ret()

    # _bisect_cubic: D8=c3, D9=c2, D10=c1, D11=c0, D6=lo, D7=hi -> D0=root
    asm.label("_bisect_cubic")
    asm.stp_pre(FP, LR, SP, -16)
    asm.fmov_d(0, 8)
    asm.fmov_d(1, 9)
    asm.fmov_d(2, 10)
    asm.fmov_d(3, 11)
    asm.fmov_d(4, 6)
    asm.bl("_eval_cubic")
    asm.fcmp_d_zero(5)
    asm.b_cond("ne", "_bis_chk_hi")
    asm.fmov_d(0, 6)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_bis_chk_hi")
    asm.fmov_d(12, 5)  # d12 = flo
    asm.fmov_d(4, 7)
    asm.bl("_eval_cubic")
    asm.fcmp_d_zero(5)
    asm.b_cond("ne", "_bis_loop_init")
    asm.fmov_d(0, 7)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_bis_loop_init")
    asm.ldr_d_lit(13, "k_half")
    asm.movz(9, 80)
    asm.label("_bis_loop")
    asm.fadd_d(4, 6, 7)
    asm.fmul_d(4, 4, 13)  # mid = 0.5*(lo+hi)
    asm.bl("_eval_cubic")
    asm.fcmp_d_zero(5)
    asm.b_cond("ne", "_bis_sign")
    asm.fmov_d(0, 4)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_bis_sign")
    # Same sign iff flo * fmid > 0 (use D20 scratch so D14..D19 stay preserved)
    asm.fmul_d(20, 12, 5)
    asm.fcmp_d_zero(20)
    asm.b_cond("le", "_bis_set_hi")
    asm.fmov_d(6, 4)
    asm.fmov_d(12, 5)
    asm.b("_bis_next")
    asm.label("_bis_set_hi")
    asm.fmov_d(7, 4)
    asm.label("_bis_next")
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_bis_loop")
    asm.fadd_d(0, 6, 7)
    asm.fmul_d(0, 0, 13)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # _solve_oster_cubic: loads from STATE, returns D0 = best b_star
    # Uses stack to store candidate roots (3 * 8 = 24 bytes -> 32 bytes aligned)
    asm.label("_solve_oster_cubic")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 32)

    asm.ldr_d(16, STATE, WS_TSS_Y)
    asm.ldr(9, STATE, WS_N)
    asm.ucvtf_d_x(17, 9)
    asm.fdiv_d(16, 16, 17)  # d16 = sigma_y2
    asm.ldr_d(18, STATE, WS_TSS_D)
    asm.fdiv_d(18, 18, 17)  # d18 = sigma_d2
    asm.ldr_d_lit(19, "k_one")
    asm.ldr_d(20, STATE, WS_R2_DX)
    asm.fsub_d(20, 19, 20)
    asm.fmul_d(20, 18, 20)  # d20 = tau_x = sigma_d2 * (1 - r2_dx)
    asm.fsub_d(21, 18, 20)  # d21 = sigma_d2 - tau_x

    asm.ldr_d(22, STATE, WS_BETA_SHORT)
    asm.ldr_d(23, STATE, WS_OLS_EST)
    asm.fsub_d(22, 22, 23)  # d22 = delta_beta
    asm.ldr_d(24, STATE, WS_R2_FULL)
    asm.ldr_d(25, STATE, WS_R2_SHORT)
    asm.fsub_d(24, 24, 25)  # d24 = delta_r
    asm.ldr_d(25, STATE, WS_OSTER_RMAX_EFF)
    asm.ldr_d(26, STATE, WS_R2_FULL)
    asm.fsub_d(25, 25, 26)  # d25 = delta_max
    asm.ldr_d(26, STATE, WS_OSTER_DELTA)  # d26 = delta

    # c3 = (delta - 1) * tau_x * (sigma_d2 - tau_x)
    asm.fsub_d(8, 26, 19)
    asm.fmul_d(8, 8, 20)
    asm.fmul_d(8, 8, 21)

    # c2 = (delta - 2) * tau_x * sigma_d2 * delta_beta
    asm.ldr_d_lit(27, "k_two")
    asm.fsub_d(9, 26, 27)
    asm.fmul_d(9, 9, 20)
    asm.fmul_d(9, 9, 18)
    asm.fmul_d(9, 9, 22)

    # c1 = delta * (sigma_d2 - tau_x) * sigma_y2 * delta_max
    #      - tau_x * (sigma_y2 * delta_r + sigma_d2 * delta_beta^2)
    asm.fmul_d(10, 26, 21)
    asm.fmul_d(10, 10, 16)
    asm.fmul_d(10, 10, 25)
    asm.fmul_d(27, 16, 24)  # sigma_y2 * delta_r
    asm.fmul_d(28, 22, 22)
    asm.fmadd_d(27, 18, 28, 27)
    asm.fmsub_d(10, 20, 27, 10)  # d10 = c1

    # c0 = delta * sigma_d2 * delta_beta * sigma_y2 * delta_max
    asm.fmul_d(11, 26, 18)
    asm.fmul_d(11, 11, 22)
    asm.fmul_d(11, 11, 16)
    asm.fmul_d(11, 11, 25)

    # scale = |c2| + |c1| + |c0| + 1.0
    asm.fabs_d(0, 9)
    asm.fabs_d(1, 10)
    asm.fabs_d(2, 11)
    asm.fadd_d(0, 0, 1)
    asm.fadd_d(0, 0, 2)
    asm.fadd_d(0, 0, 19)
    asm.ldr_d_lit(1, "k_eps_piv")
    asm.fmul_d(0, 0, 1)
    asm.fabs_d(1, 8)
    asm.fcmp_d(1, 0)
    asm.b_cond("gt", "_ost_full_cubic")

    # Quadratic / linear fallback (includes delta == 1.0)
    asm.fabs_d(0, 10)
    asm.fabs_d(1, 11)
    asm.fadd_d(0, 0, 1)
    asm.fadd_d(0, 0, 19)
    asm.ldr_d_lit(1, "k_eps_piv")
    asm.fmul_d(0, 0, 1)
    asm.fabs_d(1, 9)
    asm.fcmp_d(1, 0)
    asm.b_cond("gt", "_ost_quad")
    asm.fcmp_d_zero(10)
    asm.b_cond("ne", "_ost_lin")
    asm.ldr_d_lit(0, "k_qnan_u64")
    asm.b("_ost_ret")
    asm.label("_ost_lin")
    asm.fneg_d(0, 11)
    asm.fdiv_d(0, 0, 10)
    asm.b("_ost_ret")

    asm.label("_ost_quad")
    asm.fmul_d(0, 10, 10)
    asm.ldr_d_lit(1, "k_four")
    asm.fmul_d(2, 9, 11)
    asm.fmsub_d(0, 1, 2, 0)  # disc = c1^2 - 4*c2*c0
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_ost_quad_ok")
    asm.ldr_d_lit(0, "k_qnan_u64")
    asm.b("_ost_ret")
    asm.label("_ost_quad_ok")
    asm.fsqrt_d(0, 0)
    # Smaller root via Vieta avoids cancellation.
    asm.fcmp_d_zero(10)
    asm.b_cond("ge", "_ost_sd")
    asm.fneg_d(0, 0)
    asm.label("_ost_sd")
    asm.fadd_d(0, 10, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", "_ost_ret")
    asm.fadd_d(1, 11, 11)
    asm.fneg_d(1, 1)
    asm.fdiv_d(0, 1, 0)
    asm.b("_ost_ret")

    # Full cubic: normalize so c3 > 0
    asm.label("_ost_full_cubic")
    asm.fcmp_d_zero(8)
    asm.b_cond("gt", "_ost_norm_done")
    asm.fneg_d(8, 8)
    asm.fneg_d(9, 9)
    asm.fneg_d(10, 10)
    asm.fneg_d(11, 11)
    asm.label("_ost_norm_done")

    # disc_d = c2^2 - 3*c3*c1
    asm.fmul_d(0, 9, 9)
    asm.ldr_d_lit(1, "k_three")
    asm.fmul_d(2, 8, 10)
    asm.fmsub_d(0, 1, 2, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_ost_3intervals")

    # Unique real root around 0
    asm.fcmp_d_zero(11)
    asm.b_cond("ne", "_ost_uniq_nz")
    asm.ldr_d_lit(0, "k_zero")
    asm.b("_ost_ret")
    asm.label("_ost_uniq_nz")
    asm.fmov_d(0, 8)
    asm.fmov_d(1, 9)
    asm.fmov_d(2, 10)
    asm.fmov_d(3, 11)
    asm.ldr_d_lit(14, "k_two")
    asm.fcmp_d_zero(11)
    asm.b_cond("gt", "_ost_u_pos")
    # f(0) < 0: step right
    asm.ldr_d_lit(6, "k_zero")
    asm.ldr_d_lit(7, "k_one")
    asm.movz(12, 1024)
    asm.label("_ost_u_r_loop")
    asm.subs_imm(12, 12, 1)
    asm.b_cond("eq", "_ost_invalid")
    asm.fmov_d(4, 7)
    asm.bl("_eval_cubic")
    asm.fcmp_d_zero(5)
    asm.b_cond("ge", "_ost_u_bis")
    asm.fmov_d(6, 7)
    asm.fmul_d(7, 7, 14)
    asm.b("_ost_u_r_loop")
    asm.label("_ost_u_pos")
    asm.ldr_d_lit(7, "k_zero")
    asm.ldr_d_lit(6, "k_one")
    asm.fneg_d(6, 6)
    asm.movz(12, 1024)
    asm.label("_ost_u_l_loop")
    asm.subs_imm(12, 12, 1)
    asm.b_cond("eq", "_ost_invalid")
    asm.fmov_d(4, 6)
    asm.bl("_eval_cubic")
    asm.fcmp_d_zero(5)
    asm.b_cond("le", "_ost_u_bis")
    asm.fmov_d(7, 6)
    asm.fmul_d(6, 6, 14)
    asm.b("_ost_u_l_loop")
    asm.label("_ost_u_bis")
    asm.bl("_bisect_cubic")
    asm.b("_ost_ret")

    # 3 monotone intervals: (-inf, r1], [r1, r2], [r2, +inf)
    asm.label("_ost_3intervals")
    asm.fsqrt_d(0, 0)  # sqrt(disc_d)
    asm.ldr_d_lit(1, "k_three")
    asm.fmul_d(1, 1, 8)  # 3*c3
    asm.fneg_d(2, 9)
    asm.fsub_d(14, 2, 0)
    asm.fdiv_d(14, 14, 1)  # d14 = r1
    asm.fadd_d(15, 2, 0)
    asm.fdiv_d(15, 15, 1)  # d15 = r2

    asm.fmov_d(0, 8)
    asm.fmov_d(1, 9)
    asm.fmov_d(2, 10)
    asm.fmov_d(3, 11)
    asm.fmov_d(4, 14)
    asm.bl("_eval_cubic")
    asm.fmov_d(16, 5)  # d16 = f1
    asm.fmov_d(4, 15)
    asm.bl("_eval_cubic")
    asm.fmov_d(17, 5)  # d17 = f2

    # _bisect_cubic clobbers x9 only, preserves x10..x15!
    # r1, r2, f1, f2 stay in D14..D17 (preserved by _bisect_cubic / _eval_cubic).
    asm.movz(10, 0)  # x10 = n_roots
    asm.ldr_d_lit(18, "k_one")
    asm.ldr_d_lit(19, "k_two")

    # Interval 1: (-inf, r1] if f1 >= 0
    asm.fcmp_d_zero(16)
    asm.b_cond("lt", "_ost_int2")
    asm.fsub_d(6, 14, 18)  # lo = r1 - 1
    asm.movz(12, 1024)
    asm.label("_ost_int1_grow")
    asm.subs_imm(12, 12, 1)
    asm.b_cond("eq", "_ost_invalid")
    asm.fmov_d(0, 8)
    asm.fmov_d(1, 9)
    asm.fmov_d(2, 10)
    asm.fmov_d(3, 11)
    asm.fmov_d(4, 6)
    asm.bl("_eval_cubic")
    asm.fcmp_d_zero(5)
    asm.b_cond("le", "_ost_int1_bis")
    asm.fsub_d(0, 14, 6)
    asm.fmsub_d(6, 19, 0, 14)  # r1 - 2*(r1 - lo)
    asm.b("_ost_int1_grow")
    asm.label("_ost_int1_bis")
    asm.fmov_d(7, 14)
    asm.bl("_bisect_cubic")
    asm.str_d_reg_lsl3(0, SP, 10)
    asm.add_imm(10, 10, 1)

    # Interval 2: [r1, r2] if f1 * f2 <= 0
    asm.label("_ost_int2")
    asm.fmul_d(0, 16, 17)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_ost_int3")
    asm.fmov_d(6, 14)
    asm.fmov_d(7, 15)
    asm.bl("_bisect_cubic")
    asm.str_d_reg_lsl3(0, SP, 10)
    asm.add_imm(10, 10, 1)

    # Interval 3: [r2, +inf) if f2 <= 0
    asm.label("_ost_int3")
    asm.fcmp_d_zero(17)
    asm.b_cond("gt", "_ost_pick_root")
    asm.fadd_d(7, 15, 18)  # hi = r2 + 1
    asm.movz(12, 1024)
    asm.label("_ost_int3_grow")
    asm.subs_imm(12, 12, 1)
    asm.b_cond("eq", "_ost_invalid")
    asm.fmov_d(0, 8)
    asm.fmov_d(1, 9)
    asm.fmov_d(2, 10)
    asm.fmov_d(3, 11)
    asm.fmov_d(4, 7)
    asm.bl("_eval_cubic")
    asm.fcmp_d_zero(5)
    asm.b_cond("ge", "_ost_int3_bis")
    asm.fsub_d(0, 7, 15)
    asm.fmadd_d(7, 19, 0, 15)  # r2 + 2*(hi - r2)
    asm.b("_ost_int3_grow")
    asm.label("_ost_int3_bis")
    asm.fmov_d(6, 15)
    asm.bl("_bisect_cubic")
    asm.str_d_reg_lsl3(0, SP, 10)
    asm.add_imm(10, 10, 1)

    asm.label("_ost_pick_root")
    asm.cbnz(10, "_ost_pick_loop_init")
    asm.label("_ost_invalid")
    asm.ldr_d_lit(0, "k_qnan_u64")
    asm.b("_ost_ret")
    asm.label("_ost_pick_loop_init")
    asm.ldr_d(0, SP, 0)
    asm.fabs_d(1, 0)
    asm.movz(11, 1)
    asm.label("_ost_pick_loop")
    asm.cmp(11, 10)
    asm.b_cond("ge", "_ost_ret")
    asm.ldr_d_reg_lsl3(2, SP, 11)
    asm.fabs_d(3, 2)
    asm.fcmp_d(3, 1)
    asm.b_cond("ge", "_ost_pick_next")
    asm.fmov_d(0, 2)
    asm.fmov_d(1, 3)
    asm.label("_ost_pick_next")
    asm.add_imm(11, 11, 1)
    asm.b("_ost_pick_loop")

    asm.label("_ost_ret")
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def build_sensemakr_kernel(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()
    _emit_rodata(asm)

    # ---------------- Entry Point ----------------
    # X0 = argc, X1 = argv
    asm.cmp_imm(0, 3)
    asm.b_cond("ge", "_argc_ok")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    asm.ldr(20, 1, 8)  # argv[1] = in_path
    asm.ldr(21, 1, 16)  # argv[2] = out_path

    # Open & mmap input file (min_size = 128)
    asm.mov(0, 20)
    asm.mov_imm64(1, IN_HDR_SIZE)
    asm.bl("_open_mmap_ro")
    asm.mov(20, 0)  # x20 = in_ptr
    asm.mov(22, 1)  # x22 = in_size

    # Validate magic "SNMK0001"
    asm.ldr(0, 20, IN_MAGIC)
    asm.mov_imm64(1, MAGIC_IN)
    asm.cmp(0, 1)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 4)

    asm.label("_magic_ok")
    asm.ldr(9, 20, IN_N)
    asm.ldr(10, 20, IN_KX)
    asm.ldr(11, 20, IN_KB)
    asm.ldr(12, 20, IN_MG)
    asm.ldr(13, 20, IN_HAS_IV)

    # Bounds checks: 1 <= K_x <= 32, N >= K_x + 3, has_iv <= 1, K_b <= K_x, 1 <= M_g <= 101
    asm.cbnz(10, "_kx_nz")
    emit_exit(asm, 3)
    asm.label("_kx_nz")
    asm.cmp_imm(10, MAX_KX)
    asm.b_cond("ls", "_kx_ok")
    emit_exit(asm, 3)
    asm.label("_kx_ok")
    asm.add_imm(14, 10, 3)
    asm.cmp(9, 14)
    asm.b_cond("hs", "_n_ok")
    emit_exit(asm, 3)
    asm.label("_n_ok")
    # Leave room for 35 columns and header without u64 wraparound.
    asm.lsr_imm(14, 9, 55)
    asm.cbz(14, "_size_safe")
    emit_exit(asm, 3)
    asm.label("_size_safe")
    asm.cmp_imm(13, 1)
    asm.b_cond("ls", "_iv_ok")
    emit_exit(asm, 3)
    asm.label("_iv_ok")
    asm.cmp(11, 10)
    asm.b_cond("ls", "_kb_ok")
    emit_exit(asm, 3)
    asm.label("_kb_ok")
    asm.cbnz(12, "_mg_nz")
    emit_exit(asm, 3)
    asm.label("_mg_nz")
    asm.cmp_imm(12, MAX_MG)
    asm.b_cond("ls", "_mg_ok")
    emit_exit(asm, 3)

    # Check exact input file size: 128 + (2 + has_iv + K_x) * N * 8 + K_b * 8
    asm.label("_mg_ok")
    asm.add_imm(14, 13, 2)
    asm.add(14, 14, 10)  # x14 = P_all
    asm.mul(15, 14, 9)
    asm.lsl_imm(15, 15, 3)
    asm.add_imm(15, 15, IN_HDR_SIZE)
    asm.add(15, 15, 11, shift_lsl=3)
    asm.cmp(22, 15)
    asm.b_cond("eq", "_size_ok")
    emit_exit(asm, 3)

    asm.label("_size_ok")
    # Compute output size: 288 + K_b * 80 + (3 + 3 * has_iv) * M_g * M_g * 8
    asm.movz(15, 3)
    asm.cbz(13, "_out_no_iv")
    asm.movz(15, 6)
    asm.label("_out_no_iv")
    asm.mul(16, 12, 12)  # M_g^2
    asm.mul(15, 15, 16)
    asm.lsl_imm(15, 15, 3)
    asm.movz(16, 80)
    asm.madd(15, 11, 16, 15)
    asm.add_imm(15, 15, OUT_HDR_SIZE)  # x15 = out_bytes

    asm.mov_imm64(16, OFF_OUT_BUF)
    asm.add(23, 16, 15)  # x23 = ws_total_bytes

    # Save registers before emit_mmap_anon (clobbers x0-x5, x16)
    asm.mov(24, 9)  # N
    asm.mov(25, 10)  # K_x
    asm.mov(26, 11)  # K_b
    asm.mov(27, 12)  # M_g
    asm.mov(28, 13)  # has_iv
    # Save out_bytes in x29 temporarily (before setting FP) or push on stack
    asm.stp_pre(15, 14, SP, -16)  # [out_bytes, P_all]
    emit_mmap_anon(asm, 23, STATE)  # x19 = ws_base
    asm.ldp_post(15, 14, SP, 16)

    asm.str(20, STATE, WS_IN_PTR)
    asm.str(22, STATE, WS_IN_SIZE)
    asm.str(21, STATE, WS_OUT_PATH_PTR)
    asm.str(23, STATE, WS_WS_TOTAL_BYTES)
    _ws_addr(asm, 0, OFF_OUT_BUF)
    asm.str(0, STATE, WS_OUT_PTR)
    asm.str(15, STATE, WS_OUT_BYTES)

    asm.str(24, STATE, WS_N)
    asm.str(25, STATE, WS_KX)
    asm.str(26, STATE, WS_KB)
    asm.str(27, STATE, WS_MG)
    asm.str(28, STATE, WS_HAS_IV)
    asm.str(14, STATE, WS_P_ALL)
    asm.add_imm(0, 28, 2)
    asm.str(0, STATE, WS_X_START)
    asm.add_imm(0, 25, 1)
    asm.str(0, STATE, WS_P_W)
    asm.sub(0, 24, 25)
    asm.sub_imm(0, 0, 1)
    asm.str(0, STATE, WS_DOF)

    # Validate header f64 parameters & copy into WS
    asm.ldr_d_lit(16, "k_zero")
    asm.ldr_d_lit(17, "k_one")

    asm.ldr_d(0, 20, IN_Q)
    _check_finite_d(asm, 0, 9, 3)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_q_gt0")
    emit_exit(asm, 3)
    asm.label("_q_gt0")
    asm.str_d(0, STATE, WS_Q)

    asm.ldr_d(0, 20, IN_TCRIT)
    _check_finite_d(asm, 0, 9, 3)
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_tc_ok")
    emit_exit(asm, 3)
    asm.label("_tc_ok")
    asm.str_d(0, STATE, WS_TCRIT)
    asm.ldr_d(0, 20, 112)  # optional AR critical value
    _check_finite_d(asm, 0, 9, 3)
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_ar_tc_ok")
    emit_exit(asm, 3)
    asm.label("_ar_tc_ok")

    asm.ldr_d(0, 20, IN_KD)
    _check_finite_d(asm, 0, 9, 3)
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_kd_ok")
    emit_exit(asm, 3)
    asm.label("_kd_ok")
    asm.str_d(0, STATE, WS_KD)

    asm.ldr_d(0, 20, IN_KY)
    _check_finite_d(asm, 0, 9, 3)
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_ky_ok")
    emit_exit(asm, 3)
    asm.label("_ky_ok")
    asm.str_d(0, STATE, WS_KY)

    asm.ldr_d(0, 20, IN_OSTER_RMAX)
    _check_finite_d(asm, 0, 9, 3)
    asm.str_d(0, STATE, WS_OSTER_RMAX)

    asm.ldr_d(0, 20, IN_OSTER_DELTA)
    _check_finite_d(asm, 0, 9, 3)
    asm.str_d(0, STATE, WS_OSTER_DELTA)

    asm.ldr_d(0, 20, IN_TAU0)
    _check_finite_d(asm, 0, 9, 3)
    asm.str_d(0, STATE, WS_TAU0)

    asm.ldr_d(0, 20, IN_GRID_MAX_R2)
    _check_finite_d(asm, 0, 9, 3)
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_gmax_ge0")
    emit_exit(asm, 3)
    asm.label("_gmax_ge0")
    asm.fcmp_d(0, 17)
    asm.b_cond("lt", "_gmax_ok")
    emit_exit(asm, 3)
    asm.label("_gmax_ok")
    asm.str_d(0, STATE, WS_GRID_MAX_R2)

    # Compute g_step = (M_g > 1) ? grid_max_r2 / (M_g - 1) : 0.0
    asm.cmp_imm(27, 1)
    asm.b_cond("gt", "_gstep_calc")
    asm.str_d(16, STATE, WS_G_STEP)
    asm.b("_setup_ptrs")
    asm.label("_gstep_calc")
    asm.sub_imm(9, 27, 1)
    asm.ucvtf_d_x(1, 9)
    asm.fdiv_d(0, 0, 1)
    asm.str_d(0, STATE, WS_G_STEP)

    # Setup column pointers WS_COLS[0..P_all-1] and validate bench_idx[0..K_b-1]
    asm.label("_setup_ptrs")
    asm.add_imm(9, 20, IN_HDR_SIZE)  # cur_ptr
    _ws_addr(asm, 10, WS_COLS)
    asm.lsl_imm(11, 24, 3)  # N * 8
    asm.movz(12, 0)
    asm.label("_col_ptr_loop")
    asm.cmp(12, 14)
    asm.b_cond("ge", "_col_ptr_done")
    asm.str_reg_lsl3(9, 10, 12)
    asm.add(9, 9, 11)
    asm.add_imm(12, 12, 1)
    asm.b("_col_ptr_loop")

    asm.label("_col_ptr_done")
    asm.str(9, STATE, WS_BENCH_PTR)
    asm.movz(12, 0)
    asm.label("_bench_chk_loop")
    asm.cmp(12, 26)
    asm.b_cond("ge", "_finite_data_chk")
    asm.ldr_reg_lsl3(13, 9, 12)
    asm.cmp(13, 25)
    asm.b_cond("lo", "_bench_chk_next")
    emit_exit(asm, 3)
    asm.label("_bench_chk_next")
    asm.add_imm(12, 12, 1)
    asm.b("_bench_chk_loop")

    # Validate all P_all * N input floats are finite (before compute timer)
    asm.label("_finite_data_chk")
    asm.add_imm(9, 20, IN_HDR_SIZE)
    asm.mul(10, 14, 24)  # P_all * N
    # FMAX propagates NaNs. Four independent lanes of absolute maxima
    # catch either infinity too, with one exponent check per bulk scan.
    asm.lsr_imm(11, 10, 3)
    asm.cbz(11, "_fin_scalar")
    for reg in range(4):
        asm.movi_2d_zero(reg)
    asm.label("_fin_bulk")
    asm.ldp_q_post(4, 5, 9, 32)
    asm.ldp_q_post(6, 7, 9, 32)
    for reg in range(4):
        asm.fabs_2d(reg+4, reg+4)
        asm.fmax_2d(reg, reg, reg+4)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_fin_bulk")
    asm.fmax_2d(0, 0, 1)
    asm.fmax_2d(2, 2, 3)
    asm.fmax_2d(0, 0, 2)
    asm.fmaxp_d(0, 0)
    _check_finite_d(asm, 0, 12, 3)
    asm.ubfx(10, 10, 0, 3)
    asm.label("_fin_scalar")
    asm.mov_imm64(11, 0x7FF)
    asm.label("_fin_data_loop")
    asm.cbz(10, "_compute_start")
    asm.ldr(12, 9, 0)
    asm.ubfx(12, 12, 52, 11)
    asm.cmp(12, 11)
    asm.b_cond("ne", "_fin_data_next")
    emit_exit(asm, 3)
    asm.label("_fin_data_next")
    asm.add_imm(9, 9, 8)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_fin_data_loop")

    # ---------------- Compute Timer Start ----------------
    asm.label("_compute_start")
    asm.isb()
    asm.mrs_cntvct(9)
    asm.mrs_cntfrq(10)
    asm.str(9, STATE, WS_T0)
    asm.str(10, STATE, WS_FREQ)

    # ---------------- Stage 1: Moments of Y & D (NEON 2-wide) ----------------
    _ws_addr(asm, 10, WS_COLS)
    asm.ldr(20, 10, 0)  # x20 = y_ptr
    asm.ldr(21, 10, 8)  # x21 = d_ptr
    asm.ldr(22, STATE, WS_N)  # x22 = N

    asm.movi_2d_zero(0)  # v0 = sum_y vec
    asm.movi_2d_zero(1)  # v1 = sum_d vec
    asm.mov(9, 20)
    asm.mov(10, 21)
    asm.lsr_imm(11, 22, 1)  # N // 2
    asm.cbz(11, "_m1_tail")
    asm.label("_m1_loop")
    asm.ldr_q_post(2, 9, 16)
    asm.ldr_q_post(3, 10, 16)
    asm.fadd_2d(0, 0, 2)
    asm.fadd_2d(1, 1, 3)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_m1_loop")

    asm.label("_m1_tail")
    asm.faddp_d(0, 0)
    asm.faddp_d(1, 1)
    asm.tbz(22, 0, "_m1_done")
    asm.ldr_d(2, 9, 0)
    asm.ldr_d(3, 10, 0)
    asm.fadd_d(0, 0, 2)
    asm.fadd_d(1, 1, 3)

    asm.label("_m1_done")
    asm.ucvtf_d_x(4, 22)
    asm.fdiv_d(0, 0, 4)  # d0 = mean_y
    asm.fdiv_d(1, 1, 4)  # d1 = mean_d
    asm.dup_2d_elem0(16, 0)  # v16 = [mean_y, mean_y]
    asm.dup_2d_elem0(17, 1)  # v17 = [mean_d, mean_d]

    asm.movi_2d_zero(4)  # v4 = tss_y
    asm.movi_2d_zero(5)  # v5 = tss_d
    asm.movi_2d_zero(6)  # v6 = cov_yd
    asm.mov(9, 20)
    asm.mov(10, 21)
    asm.lsr_imm(11, 22, 1)
    asm.cbz(11, "_m2_tail")
    asm.label("_m2_loop")
    asm.ldr_q_post(2, 9, 16)
    asm.ldr_q_post(3, 10, 16)
    asm.fsub_2d(2, 2, 16)
    asm.fsub_2d(3, 3, 17)
    asm.fmla_2d(4, 2, 2)
    asm.fmla_2d(5, 3, 3)
    asm.fmla_2d(6, 2, 3)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_m2_loop")

    asm.label("_m2_tail")
    asm.faddp_d(4, 4)
    asm.faddp_d(5, 5)
    asm.faddp_d(6, 6)
    asm.tbz(22, 0, "_m2_done")
    asm.ldr_d(2, 9, 0)
    asm.ldr_d(3, 10, 0)
    asm.fsub_d(2, 2, 0)
    asm.fsub_d(3, 3, 1)
    asm.fmadd_d(4, 2, 2, 4)
    asm.fmadd_d(5, 3, 3, 5)
    asm.fmadd_d(6, 2, 3, 6)

    asm.label("_m2_done")
    asm.fcmp_d_zero(4)
    asm.b_cond("gt", "_tssy_ok")
    emit_exit(asm, 5)
    asm.label("_tssy_ok")
    asm.fcmp_d_zero(5)
    asm.b_cond("gt", "_tssd_ok")
    emit_exit(asm, 5)
    asm.label("_tssd_ok")
    asm.str_d(4, STATE, WS_TSS_Y)
    asm.str_d(5, STATE, WS_TSS_D)
    asm.str_d(6, STATE, WS_COV_YD)
    asm.fdiv_d(7, 6, 5)  # beta_short
    asm.str_d(7, STATE, WS_BETA_SHORT)
    asm.fmul_d(8, 6, 6)
    asm.fmul_d(9, 5, 4)
    asm.fdiv_d(8, 8, 9)  # r2_short
    asm.str_d(8, STATE, WS_R2_SHORT)

    # ---------------- Stage 2: Symmetric Gram Matrix G = M^T M (4x2-wide NEON) ----------------
    asm.ldr(23, STATE, WS_P_ALL)  # x23 = P_all
    _ws_addr(asm, 24, WS_COLS)  # x24 = cols_ptr
    _ws_addr(asm, 25, OFF_G)  # x25 = G_ptr
    asm.movz(26, MAX_P)  # stride 35

    asm.movz(20, 0)  # a = 0
    asm.label("_gram_a_loop")
    asm.cmp(20, 23)
    asm.b_cond("ge", "_gram_done")
    asm.ldr_reg_lsl3(21, 24, 20)  # ptr_a

    asm.mov(27, 20)  # b = a
    asm.label("_gram_b_loop")
    asm.cmp(27, 23)
    asm.b_cond("ge", "_gram_a_next")
    # Share each A vector across four B columns. v0..15 hold four
    # independent partial sums per output, v16..23 stream paired loads.
    asm.sub(12, 23, 27)
    asm.cmp_imm(12, 4)
    asm.b_cond("lo", "_gram_single")
    for width in (4, 1):
        tag = f"_dot{width}"
        if width == 1:
            asm.label("_gram_single")
        asm.mov(9, 21)
        for j in range(width):
            asm.add_imm(15, 27, j)
            asm.ldr_reg_lsl3(10+j, 24, 15)
            for k in range(4):
                asm.movi_2d_zero(4*j+k)
        asm.lsr_imm(14, 22, 3)
        asm.cbz(14, tag+"_tail")
        asm.label(tag+"_bulk")
        for k in (0, 2):
            asm.ldp_q_post(16, 17, 9, 32)
            for j in range(width):
                b = 18 + 2*j
                asm.ldp_q_post(b, b+1, 10+j, 32)
                asm.fmla_2d(4*j+k, 16, b)
                asm.fmla_2d(4*j+k+1, 17, b+1)
        asm.subs_imm(14, 14, 1)
        asm.b_cond("ne", tag+"_bulk")
        for j in range(width):
            a = j*4
            asm.fadd_2d(a, a, a+1)
            asm.fadd_2d(a+2, a+2, a+3)
            asm.fadd_2d(a, a, a+2)
        asm.label(tag+"_tail")
        asm.ubfx(14, 22, 1, 2)
        asm.cbz(14, tag+"_reduce")
        asm.label(tag+"_pairs")
        asm.ldr_q_post(16, 9, 16)
        for j in range(width):
            asm.ldr_q_post(17, 10+j, 16)
            asm.fmla_2d(4*j, 16, 17)
        asm.subs_imm(14, 14, 1)
        asm.b_cond("ne", tag+"_pairs")
        asm.label(tag+"_reduce")
        for j in range(width):
            asm.faddp_d(j*4, j*4)
        asm.tbz(22, 0, tag+"_store")
        asm.ldr_d(16, 9, 0)
        for j in range(width):
            asm.ldr_d(17, 10+j, 0)
            asm.fmadd_d(j*4, 16, 17, j*4)
        asm.label(tag+"_store")
        for j in range(width):
            asm.mul(12, 20, 26)
            asm.add(12, 12, 27)
            asm.str_d_reg_lsl3(j*4, 25, 12)
            asm.mul(13, 27, 26)
            asm.add(13, 13, 20)
            asm.str_d_reg_lsl3(j*4, 25, 13)
            asm.add_imm(27, 27, 1)
        asm.b("_gram_b_loop")

    asm.label("_gram_a_next")
    asm.add_imm(20, 20, 1)
    asm.b("_gram_a_loop")

    # ---------------- Stage 3: Invert WtW and XtX, Solve OLS & D~X ----------------
    asm.label("_gram_done")
    # Build WtW into OFF_XTX_INV temporarily, then invert into OFF_WTW_INV
    asm.ldr(20, STATE, WS_P_W)  # p_w = 1 + K_x
    asm.ldr(21, STATE, WS_X_START)  # x_start = 2 + has_iv
    asm.ldr(22, STATE, WS_KX)
    _ws_addr(asm, 24, OFF_XTX_INV)  # temp A for WtW
    _ws_addr(asm, 27, WS_WTY)

    # Row 0 of WtW (col 1 of G) and Wty[0] = G[0][1]
    asm.ldr_d(0, 25, 8)  # G[0][1]
    asm.str_d(0, 27, 0)
    asm.movz(9, 1)
    asm.mul(10, 9, 26)
    asm.add(10, 10, 9)
    asm.ldr_d_reg_lsl3(0, 25, 10)  # G[1][1]
    asm.str_d(0, 24, 0)

    asm.movz(9, 0)  # j = 0..K_x-1
    asm.label("_wtw_r0_loop")
    asm.cmp(9, 22)
    asm.b_cond("ge", "_wtw_rows")
    asm.add(10, 21, 9)  # x_start + j
    asm.ldr_d_reg_lsl3(0, 25, 10)  # G[0][x_start+j]
    asm.add_imm(11, 9, 1)
    asm.str_d_reg_lsl3(0, 27, 11)  # Wty[1+j]
    asm.add(12, 26, 10)  # 1*35 + x_start + j
    asm.ldr_d_reg_lsl3(0, 25, 12)  # G[1][x_start+j]
    asm.str_d_reg_lsl3(0, 24, 11)  # WtW[0][1+j]
    asm.mul(13, 11, 20)
    asm.str_d_reg_lsl3(0, 24, 13)  # WtW[1+j][0]
    asm.add_imm(9, 9, 1)
    asm.b("_wtw_r0_loop")

    asm.label("_wtw_rows")
    asm.movz(9, 0)  # i = 0..K_x-1
    asm.label("_wtw_ri")
    asm.cmp(9, 22)
    asm.b_cond("ge", "_wtw_invert")
    asm.movz(10, 0)
    asm.label("_wtw_rj")
    asm.cmp(10, 22)
    asm.b_cond("ge", "_wtw_ri_next")
    asm.add(11, 21, 9)
    asm.add(12, 21, 10)
    asm.mul(13, 11, 26)
    asm.add(13, 13, 12)
    asm.ldr_d_reg_lsl3(0, 25, 13)  # G[x_start+i][x_start+j]
    asm.add_imm(14, 9, 1)
    asm.add_imm(15, 10, 1)
    asm.mul(14, 14, 20)
    asm.add(14, 14, 15)
    asm.str_d_reg_lsl3(0, 24, 14)
    asm.add_imm(10, 10, 1)
    asm.b("_wtw_rj")
    asm.label("_wtw_ri_next")
    asm.add_imm(9, 9, 1)
    asm.b("_wtw_ri")

    asm.label("_wtw_invert")
    asm.mov(0, 20)
    asm.mov(1, 24)
    _ws_addr(asm, 2, OFF_WTW_INV)
    asm.bl("_invert_matrix")

    # beta_ols = WtW_inv @ Wty, rss_ols = G[0][0] - dot(beta_ols, Wty)
    _ws_addr(asm, 24, OFF_WTW_INV)
    _ws_addr(asm, 28, WS_BETA_OLS)
    asm.ldr_d(4, 25, 0)  # d4 = G[0][0]
    asm.movz(9, 0)
    asm.label("_bols_i")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_bols_done")
    asm.ldr_d_lit(0, "k_zero")
    asm.mul(10, 9, 20)
    asm.movz(11, 0)
    asm.label("_bols_j")
    asm.cmp(11, 20)
    asm.b_cond("ge", "_bols_i_done")
    asm.add(12, 10, 11)
    asm.ldr_d_reg_lsl3(1, 24, 12)
    asm.ldr_d_reg_lsl3(2, 27, 11)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(11, 11, 1)
    asm.b("_bols_j")
    asm.label("_bols_i_done")
    asm.str_d_reg_lsl3(0, 28, 9)
    asm.ldr_d_reg_lsl3(2, 27, 9)
    asm.fmsub_d(4, 0, 2, 4)
    asm.add_imm(9, 9, 1)
    asm.b("_bols_i")

    asm.label("_bols_done")
    asm.fcmp_d_zero(4)
    asm.b_cond("gt", "_rss_ols_ok")
    emit_exit(asm, 6)
    asm.label("_rss_ols_ok")
    asm.str_d(4, STATE, WS_RSS_OLS)

    # Put XtX at STATE + 0xD000 (above AUG = 0x8000..0xC410, before OFF_OUT_BUF = 0x10000).
    OFF_TMP_XTX = 0xD000  # 8192 bytes -> 0xD000..0xF000 (< 0x10000!)
    _ws_addr(asm, 24, OFF_TMP_XTX)
    _ws_addr(asm, 27, WS_XTD)
    asm.movz(9, 0)
    asm.label("_xtx_i")
    asm.cmp(9, 22)
    asm.b_cond("ge", "_xtx_invert")
    asm.add(10, 21, 9)
    asm.add(11, 26, 10)  # G[1][x_start+i]
    asm.ldr_d_reg_lsl3(0, 25, 11)
    asm.str_d_reg_lsl3(0, 27, 9)
    asm.movz(12, 0)
    asm.label("_xtx_j")
    asm.cmp(12, 22)
    asm.b_cond("ge", "_xtx_i_next")
    asm.add(13, 21, 12)
    asm.mul(14, 10, 26)
    asm.add(14, 14, 13)
    asm.ldr_d_reg_lsl3(0, 25, 14)
    asm.mul(15, 9, 22)
    asm.add(15, 15, 12)
    asm.str_d_reg_lsl3(0, 24, 15)
    asm.add_imm(12, 12, 1)
    asm.b("_xtx_j")
    asm.label("_xtx_i_next")
    asm.add_imm(9, 9, 1)
    asm.b("_xtx_i")

    asm.label("_xtx_invert")
    asm.mov(0, 22)
    asm.mov(1, 24)
    _ws_addr(asm, 2, OFF_XTX_INV)
    asm.bl("_invert_matrix")

    # delta_dx = XtX_inv @ Xtd, rss_dx = G[1][1] - dot(delta_dx, Xtd)
    _ws_addr(asm, 24, OFF_XTX_INV)
    _ws_addr(asm, 28, WS_DELTA_DX)
    asm.add_imm(9, 26, 1)  # 1*35 + 1
    asm.ldr_d_reg_lsl3(4, 25, 9)  # G[1][1]
    asm.movz(9, 0)
    asm.label("_ddx_i")
    asm.cmp(9, 22)
    asm.b_cond("ge", "_ddx_done")
    asm.ldr_d_lit(0, "k_zero")
    asm.mul(10, 9, 22)
    asm.movz(11, 0)
    asm.label("_ddx_j")
    asm.cmp(11, 22)
    asm.b_cond("ge", "_ddx_i_done")
    asm.add(12, 10, 11)
    asm.ldr_d_reg_lsl3(1, 24, 12)
    asm.ldr_d_reg_lsl3(2, 27, 11)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(11, 11, 1)
    asm.b("_ddx_j")
    asm.label("_ddx_i_done")
    asm.str_d_reg_lsl3(0, 28, 9)
    asm.ldr_d_reg_lsl3(2, 27, 9)
    asm.fmsub_d(4, 0, 2, 4)
    asm.add_imm(9, 9, 1)
    asm.b("_ddx_i")

    asm.label("_ddx_done")
    asm.fcmp_d_zero(4)
    asm.b_cond("gt", "_rss_dx_ok")
    emit_exit(asm, 6)
    asm.label("_rss_dx_ok")
    asm.str_d(4, STATE, WS_RSS_DX)

    # ---------------- Stage 4: OLS Sensitivity & Oster (2019) Bridge ----------------
    asm.ldr(9, STATE, WS_DOF)
    asm.ucvtf_d_x(16, 9)  # d16 = dof_f
    asm.sub_imm(10, 9, 1)
    asm.ucvtf_d_x(17, 10)  # d17 = dof_f - 1
    asm.ldr_d(18, STATE, WS_RSS_OLS)

    asm.ldr_d(20, STATE, WS_BETA_OLS)  # beta_ols[0] = ols_est
    asm.str_d(20, STATE, WS_OLS_EST)
    _ws_addr(asm, 11, OFF_WTW_INV)
    asm.ldr_d(0, 11, 0)  # WtW_inv[0][0]
    asm.fdiv_d(1, 18, 16)
    asm.fmul_d(0, 1, 0)
    asm.fsqrt_d(21, 0)  # d21 = ols_se
    asm.str_d(21, STATE, WS_OLS_SE)
    asm.fdiv_d(22, 20, 21)  # d22 = ols_t
    asm.str_d(22, STATE, WS_OLS_T)

    asm.fmul_d(0, 22, 22)
    asm.fadd_d(1, 0, 16)
    asm.fdiv_d(0, 0, 1)
    asm.str_d(0, STATE, WS_PARTIAL_R2)

    asm.ldr_d(23, STATE, WS_TSS_Y)
    asm.ldr_d_lit(24, "k_one")
    asm.fdiv_d(0, 18, 23)
    asm.fsub_d(0, 24, 0)
    asm.str_d(0, STATE, WS_R2_FULL)

    asm.ldr_d(1, STATE, WS_TSS_D)
    asm.fdiv_d(2, 4, 1)  # rss_dx / tss_d
    asm.fsub_d(2, 24, 2)
    asm.ldr(9, STATE, WS_KX)
    asm.cmp_imm(9, 1)
    asm.b_cond("ne", "_dx_store")
    asm.ldr_d_lit(2, "k_zero")  # intercept-only regression
    asm.label("_dx_store")
    asm.str_d(2, STATE, WS_R2_DX)

    # f_val = |ols_t| / sqrt(dof), f_q = q * f_val, f_crit = t_crit / sqrt(dof - 1)
    asm.fsqrt_d(25, 16)  # sqrt(dof)
    asm.fsqrt_d(26, 17)  # sqrt(dof - 1)
    asm.fabs_d(0, 22)
    asm.fdiv_d(0, 0, 25)
    asm.ldr_d(1, STATE, WS_Q)
    asm.fmul_d(27, 1, 0)  # d27 = f_q
    asm.ldr_d(2, STATE, WS_TCRIT)
    asm.fdiv_d(28, 2, 26)  # d28 = f_crit
    asm.str_d(28, STATE, WS_F_CRIT)

    asm.fmov_d(0, 27)
    asm.bl("_rv_from_f")
    asm.str_d(0, STATE, WS_RV_Q)

    _rv_alpha(asm, 27, 28)
    asm.str_d(0, STATE, WS_RV_QA)

    asm.fmul_d(0, 27, 27)
    asm.fadd_d(1, 24, 0)
    asm.fdiv_d(0, 0, 1)
    asm.str_d(0, STATE, WS_EXTREME_R2DZ)

    # sign_tau, se_scale_adj, bias_scale
    asm.fmov_d(0, 24)  # 1.0
    asm.fcmp_d_zero(20)
    asm.b_cond("ge", "_stau_pos")
    asm.fneg_d(0, 0)
    asm.label("_stau_pos")
    asm.str_d(0, STATE, WS_SIGN_TAU)

    asm.fdiv_d(0, 25, 26)  # sqrt(dof / (dof - 1))
    asm.fmul_d(0, 21, 0)
    asm.str_d(0, STATE, WS_SE_SCALE_ADJ)
    asm.fmul_d(0, 21, 25)
    asm.str_d(0, STATE, WS_BIAS_SCALE)

    # Oster (2019) rmax_eff, beta_approx, beta_star, delta_star
    asm.ldr_d(0, STATE, WS_OSTER_RMAX)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_rmax_ok")
    asm.ldr_d(1, STATE, WS_R2_FULL)
    asm.ldr_d_lit(2, "k_1p3")
    asm.fmul_d(0, 1, 2)
    asm.fmin_d(0, 0, 24)
    asm.label("_rmax_ok")
    asm.str_d(0, STATE, WS_OSTER_RMAX_EFF)

    # The stability ratio is unidentified without incremental fit.
    asm.ldr_d(1, STATE, WS_R2_FULL)
    asm.ldr_d(2, STATE, WS_R2_SHORT)
    asm.fsub_d(1, 1, 2)
    asm.ldr_d_lit(2, "k_eps_piv")
    asm.fcmp_d(1, 2)
    asm.b_cond("gt", "_oster_identified")
    asm.ldr_d_lit(0, "k_qnan_u64")
    asm.str_d(0, STATE, WS_OSTER_BETA_STAR)
    asm.str_d(0, STATE, WS_OSTER_BETA_APPROX)
    asm.b("_dstar_st")
    asm.label("_oster_identified")
    asm.bl("_solve_oster_cubic")
    asm.ldr_d(1, STATE, WS_OLS_EST)
    asm.fsub_d(0, 1, 0)
    asm.str_d(0, STATE, WS_OSTER_BETA_STAR)

    # Recompute Oster scalars for approx and delta_star
    asm.ldr_d(16, STATE, WS_TSS_Y)
    asm.ldr(9, STATE, WS_N)
    asm.ucvtf_d_x(17, 9)
    asm.fdiv_d(16, 16, 17)  # sigma_y2
    asm.ldr_d(18, STATE, WS_TSS_D)
    asm.fdiv_d(18, 18, 17)  # sigma_d2
    asm.ldr_d_lit(19, "k_one")
    asm.ldr_d(20, STATE, WS_R2_DX)
    asm.fsub_d(20, 19, 20)
    asm.fmul_d(20, 18, 20)  # tau_x
    asm.fsub_d(21, 18, 20)  # sigma_d2 - tau_x

    asm.ldr_d(22, STATE, WS_BETA_SHORT)
    asm.ldr_d(23, STATE, WS_OLS_EST)
    asm.fsub_d(22, 22, 23)  # delta_beta
    asm.ldr_d(24, STATE, WS_R2_FULL)
    asm.ldr_d(25, STATE, WS_R2_SHORT)
    asm.fsub_d(24, 24, 25)  # delta_r
    asm.ldr_d(25, STATE, WS_OSTER_RMAX_EFF)
    asm.ldr_d(26, STATE, WS_R2_FULL)
    asm.fsub_d(25, 25, 26)  # delta_max

    # oster_beta_approx = ols_est - oster_delta * delta_beta * (delta_max / delta_r)
    asm.ldr_d(0, STATE, WS_OSTER_DELTA)
    asm.fmul_d(0, 0, 22)
    asm.fdiv_d(1, 25, 24)
    asm.fmsub_d(0, 0, 1, 23)
    asm.str_d(0, STATE, WS_OSTER_BETA_APPROX)

    # delta_star for tau0: b_t = ols_est - tau0
    asm.ldr_d(0, STATE, WS_TAU0)
    asm.fsub_d(0, 23, 0)  # d0 = b_t
    asm.fadd_d(1, 22, 0)  # delta_beta + b_t
    asm.fmul_d(1, 1, 1)
    asm.fmul_d(2, 16, 24)
    asm.fmadd_d(2, 18, 1, 2)
    asm.fmul_d(3, 0, 0)  # b_t^2
    asm.fmsub_d(2, 3, 20, 2)  # sigma_y2*delta_r + sigma_d2*(db+bt)^2 - bt^2*tau_x
    asm.fmul_d(2, 2, 0)
    asm.fmul_d(2, 2, 20)  # num_d

    asm.fmul_d(4, 18, 22)
    asm.fmadd_d(4, 21, 0, 4)  # sigma_d2*db + (sigma_d2-tau_x)*bt
    asm.fmul_d(5, 16, 25)
    asm.fmadd_d(5, 3, 20, 5)  # sigma_y2*delta_max + bt^2*tau_x
    asm.fmul_d(4, 4, 5)  # den_d
    asm.fcmp_d_zero(4)
    asm.b_cond("ne", "_dstar_div")
    asm.ldr_d_lit(0, "k_qnan_u64")
    asm.b("_dstar_st")
    asm.label("_dstar_div")
    asm.fdiv_d(0, 2, 4)
    asm.label("_dstar_st")
    asm.str_d(0, STATE, WS_OSTER_DELTA_STAR)

    # ---------------- Stage 5: Benchmark Covariates ----------------
    asm.ldr(20, STATE, WS_KB)
    asm.ldr(21, STATE, WS_OUT_PTR)
    asm.add_imm(21, 21, OUT_HDR_SIZE)  # bench_out ptr
    asm.ldr(22, STATE, WS_BENCH_PTR)
    asm.ldr(23, STATE, WS_P_W)
    asm.ldr(24, STATE, WS_KX)
    _ws_addr(asm, 25, OFF_WTW_INV)
    _ws_addr(asm, 26, OFF_XTX_INV)
    _ws_addr(asm, 27, WS_BETA_OLS)
    _ws_addr(asm, 28, WS_DELTA_DX)

    asm.ldr(9, STATE, WS_DOF)
    asm.ucvtf_d_x(16, 9)  # dof
    asm.add_imm(9, 9, 1)
    asm.ucvtf_d_x(17, 9)  # dof_d
    asm.ldr_d(18, STATE, WS_RSS_OLS)
    asm.fdiv_d(18, 18, 16)  # rss_ols / dof
    asm.ldr_d(19, STATE, WS_RSS_DX)  # Wait: x19 is STATE! Do NOT use d19? Wait: d19 is FP register V19, NOT x19!
    # V19/D19 is completely separate from GP register X19!
    asm.fdiv_d(19, 19, 17)  # d19 = rss_dx / dof_d

    asm.movz(9, 0)  # b = 0..K_b-1
    asm.label("_bench_loop")
    asm.cmp(9, 20)
    asm.b_cond("ge", "_bench_done")
    asm.ldr_reg_lsl3(10, 22, 9)  # j = bench_idx[b]

    # r2_yx_j
    asm.add_imm(11, 10, 1)  # 1 + j
    asm.mul(12, 11, 23)
    asm.add(12, 12, 11)
    asm.ldr_d_reg_lsl3(0, 25, 12)
    asm.fmul_d(0, 18, 0)
    asm.fsqrt_d(0, 0)
    asm.ldr_d_reg_lsl3(1, 27, 11)
    asm.fdiv_d(0, 1, 0)  # t_yx_j
    asm.fmul_d(0, 0, 0)
    asm.fadd_d(1, 0, 16)
    asm.fdiv_d(20, 0, 1)  # d20 = r2_yx_j

    # r2_dx_j
    asm.mul(12, 10, 24)
    asm.add(12, 12, 10)
    asm.ldr_d_reg_lsl3(0, 26, 12)
    asm.fmul_d(0, 19, 0)
    asm.fsqrt_d(0, 0)
    asm.ldr_d_reg_lsl3(1, 28, 10)
    asm.fdiv_d(0, 1, 0)  # t_dx_j
    asm.fmul_d(0, 0, 0)
    asm.fadd_d(1, 0, 17)
    asm.fdiv_d(21, 0, 1)  # d21 = r2_dx_j

    # Informal
    asm.ldr_d(22, STATE, WS_KD)
    asm.ldr_d(23, STATE, WS_KY)
    asm.ldr_d_lit(24, "k_one")
    asm.ldr_d_lit(25, "k_one_m_eps")

    asm.fmul_d(0, 22, 21)
    asm.fmin_d(26, 0, 25)  # inf_r2dz
    asm.fmul_d(0, 23, 20)
    asm.fmin_d(27, 0, 24)  # inf_r2yz

    asm.fmul_d(0, 27, 26)
    asm.fsub_d(1, 24, 26)
    asm.fdiv_d(0, 0, 1)
    asm.fsqrt_d(0, 0)
    asm.ldr_d(2, STATE, WS_BIAS_SCALE)
    asm.ldr_d(3, STATE, WS_SIGN_TAU)
    asm.fmul_d(2, 2, 3)
    asm.ldr_d(4, STATE, WS_OLS_EST)
    asm.fmsub_d(28, 2, 0, 4)  # d28 = inf_est

    asm.fsub_d(0, 24, 27)
    asm.fdiv_d(0, 0, 1)
    asm.fsqrt_d(0, 0)
    asm.ldr_d(5, STATE, WS_SE_SCALE_ADJ)
    asm.fmul_d(0, 5, 0)  # inf_se
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_b_inft_div")
    asm.ldr_d_lit(29, "k_qnan_u64")
    asm.b("_b_frm")
    asm.label("_b_inft_div")
    asm.ldr_d(6, STATE, WS_TAU0)
    asm.fsub_d(6, 28, 6)
    asm.fdiv_d(29, 6, 0)

    # Formal (Cinelli & Hazlett 2020 Theorem 2)
    asm.label("_b_frm")
    asm.fsub_d(1, 24, 21)  # 1 - r2_dx_j
    asm.fdiv_d(2, 21, 1)  # r2_dx_j / (1 - r2_dx_j)
    asm.fmul_d(0, 22, 2)
    asm.fmin_d(30, 0, 25)  # d30 = frm_r2dz

    asm.fmul_d(0, 22, 21)
    asm.fmin_d(0, 0, 25)  # b2
    asm.fsub_d(3, 24, 0)
    asm.fdiv_d(0, 0, 3)
    asm.fmul_d(0, 2, 0)
    asm.fmin_d(0, 0, 25)  # d0 = rho_xz_sq
    asm.fsqrt_d(3, 0)  # rho_xz
    asm.fsqrt_d(4, 23)  # sqrt(ky)
    asm.fadd_d(3, 4, 3)
    asm.fsub_d(0, 24, 0)
    asm.fsqrt_d(0, 0)
    asm.fdiv_d(3, 3, 0)
    asm.fsub_d(4, 24, 20)
    asm.fdiv_d(4, 20, 4)
    asm.fsqrt_d(4, 4)
    asm.fmul_d(3, 3, 4)  # eta
    asm.fmul_d(3, 3, 3)
    asm.fmin_d(31, 3, 24)  # d31 = frm_r2yz

    asm.fmul_d(0, 31, 30)
    asm.fsub_d(1, 24, 30)
    asm.fdiv_d(0, 0, 1)
    asm.fsqrt_d(0, 0)
    asm.ldr_d(2, STATE, WS_BIAS_SCALE)
    asm.ldr_d(3, STATE, WS_SIGN_TAU)
    asm.fmul_d(2, 2, 3)
    asm.ldr_d(4, STATE, WS_OLS_EST)
    asm.fmsub_d(8, 2, 0, 4)  # d8 = frm_est

    asm.fsub_d(0, 24, 31)
    asm.fdiv_d(0, 0, 1)
    asm.fsqrt_d(0, 0)
    asm.ldr_d(5, STATE, WS_SE_SCALE_ADJ)
    asm.fmul_d(0, 5, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_b_frmt_div")
    asm.ldr_d_lit(9, "k_qnan_u64")
    asm.b("_b_store")
    asm.label("_b_frmt_div")
    asm.ldr_d(6, STATE, WS_TAU0)
    asm.fsub_d(6, 8, 6)
    asm.fdiv_d(9, 6, 0)

    asm.label("_b_store")
    asm.str_d(21, 21, 0)
    asm.str_d(20, 21, 8)
    asm.str_d(26, 21, 16)
    asm.str_d(27, 21, 24)
    asm.str_d(28, 21, 32)
    asm.str_d(29, 21, 40)
    asm.str_d(30, 21, 48)
    asm.str_d(31, 21, 56)
    asm.str_d(8, 21, 64)
    asm.str_d(9, 21, 72)
    asm.add_imm(21, 21, 80)
    asm.add_imm(9, 9, 1)
    asm.b("_bench_loop")

    # ---------------- Stage 6: OLS Contour Grids (2-wide NEON FP64) ----------------
    asm.label("_bench_done")
    # x21 already points to start of grid_adj_est!
    asm.ldr(22, STATE, WS_MG)  # M_g
    asm.mul(23, 22, 22)
    asm.lsl_imm(23, 23, 3)  # grid_bytes = M_g^2 * 8
    asm.mov(24, 21)  # p_est
    asm.add(25, 24, 23)  # p_se
    asm.add(26, 25, 23)  # p_t

    asm.ldr_d(0, STATE, WS_G_STEP)
    asm.dup_2d_elem0(16, 0)  # v16 = [g_step, g_step]
    asm.ldr_q_lit(17, "v_one")  # v17 = [1.0, 1.0]
    asm.ldr_d(0, STATE, WS_OLS_EST)
    asm.dup_2d_elem0(18, 0)  # v18 = ols_est
    asm.ldr_d(0, STATE, WS_BIAS_SCALE)
    asm.ldr_d(1, STATE, WS_SIGN_TAU)
    asm.fmul_d(0, 0, 1)
    asm.dup_2d_elem0(19, 0)  # v19 = sign_tau * bias_scale
    asm.ldr_d(0, STATE, WS_SE_SCALE_ADJ)
    asm.dup_2d_elem0(20, 0)  # v20 = se_scale_adj
    asm.ldr_d(0, STATE, WS_TAU0)
    asm.dup_2d_elem0(21, 0)  # v21 = tau0
    asm.ldr_q_lit(22, "v_two")  # v22 = [2.0, 2.0]

    # Reuse the retired inversion scratch. Cache sqrt(y), sqrt(1-y)
    # once per pair for both surfaces, keeping the odd tail scalar.
    _ws_addr(asm, 12, OFF_AUG)
    asm.mov(11, 12)
    asm.lsr_imm(10, 22, 1)
    asm.cbz(10, "_axis_done")
    asm.ldr_q_lit(25, "v_step_idx")
    asm.label("_axis")
    asm.fmul_2d(0, 25, 16)
    asm.fsub_2d(1, 17, 0)
    asm.fsqrt_2d(0, 0)
    asm.fsqrt_2d(1, 1)
    asm.str_q_post(0, 11, 16)
    asm.str_q_post(1, 11, 16)
    asm.fadd_2d(25, 25, 22)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_axis")
    asm.label("_axis_done")

    asm.movz(9, 0)  # i = 0
    asm.label("_og_i")
    asm.cmp(9, 22)
    asm.b_cond("ge", "_og_done")
    asm.ucvtf_d_x(0, 9)
    asm.ldr_d(1, STATE, WS_G_STEP)
    asm.fmul_d(0, 0, 1)  # r2d
    asm.ldr_d_lit(3, "k_one")
    asm.fsub_d(2, 3, 0)
    asm.fdiv_d(2, 3, 2)  # inv_1mr2d
    asm.fmul_d(0, 0, 2)  # r2d * inv_1mr2d
    asm.dup_2d_elem0(23, 0)  # v23 = r2d_inv
    asm.dup_2d_elem0(24, 2)  # v24 = inv_1mr2d

    asm.fsqrt_d(5, 0)
    asm.fsqrt_d(6, 2)
    asm.dup_2d_elem0(5, 5)
    asm.dup_2d_elem0(6, 6)
    asm.mov(11, 12)
    asm.ldr_q_lit(25, "v_step_idx")  # v25 = [0.0, 1.0]
    asm.lsr_imm(10, 22, 1)  # M_g // 2
    asm.cbz(10, "_og_j_tail")
    asm.label("_og_j_vec")
    asm.ldp_q_post(1, 3, 11, 32)
    asm.fmul_2d(1, 1, 5)
    asm.orr_v16b(2, 18, 18)
    asm.fmls_2d(2, 19, 1)
    asm.fmul_2d(3, 3, 6)
    asm.fmul_2d(3, 20, 3)  # se
    asm.fsub_2d(4, 2, 21)
    asm.fdiv_2d(4, 4, 3)  # t = (est - tau0) / se
    asm.str_q_post(2, 24, 16)
    asm.str_q_post(3, 25, 16)
    asm.str_q_post(4, 26, 16)
    asm.fadd_2d(25, 25, 22)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_og_j_vec")

    asm.label("_og_j_tail")
    asm.tbz(22, 0, "_og_i_next")
    # Scalar tail at j = M_g - 1
    asm.fmul_d(0, 25, 16)  # lane 0 of v25 * g_step = r2y
    asm.fmul_d(1, 0, 23)
    asm.fsqrt_d(1, 1)
    asm.fmsub_d(2, 19, 1, 18)
    asm.fsub_d(3, 17, 0)
    asm.fmul_d(3, 3, 24)
    asm.fsqrt_d(3, 3)
    asm.fmul_d(3, 20, 3)
    asm.fsub_d(4, 2, 21)
    asm.fdiv_d(4, 4, 3)
    asm.str_d_post(2, 24, 8)
    asm.str_d_post(3, 25, 8)
    asm.str_d_post(4, 26, 8)

    asm.label("_og_i_next")
    asm.add_imm(9, 9, 1)
    asm.b("_og_i")

    # ---------------- Stage 7: 2SLS / IV & Anderson-Rubin Sensitivity ----------------
    asm.label("_og_done")
    asm.ldr(9, STATE, WS_HAS_IV)
    asm.cbz(9, "_timer_stop")

    # Compute 3x3 Schur complement S = G_UU - G_UX * XtX_inv * G_XU
    _ws_addr(asm, 20, OFF_G)
    _ws_addr(asm, 21, OFF_XTX_INV)
    _ws_addr(asm, 22, WS_S3X3)
    asm.ldr(23, STATE, WS_KX)
    asm.ldr(24, STATE, WS_X_START)
    asm.movz(25, MAX_P)

    asm.movz(9, 0)  # a = 0..2
    asm.label("_schur_a")
    asm.cmp_imm(9, 3)
    asm.b_cond("ge", "_schur_done")
    asm.mov(10, 9)  # b = a..2
    asm.label("_schur_b")
    asm.cmp_imm(10, 3)
    asm.b_cond("ge", "_schur_a_next")
    asm.ldr_d_lit(4, "k_zero")  # corr
    asm.movz(11, 0)  # r = 0..K_x-1
    asm.label("_schur_r")
    asm.cmp(11, 23)
    asm.b_cond("ge", "_schur_store")
    asm.ldr_d_lit(0, "k_zero")
    asm.mul(12, 11, 23)
    asm.movz(13, 0)  # c = 0..K_x-1
    asm.label("_schur_c")
    asm.cmp(13, 23)
    asm.b_cond("ge", "_schur_r_done")
    asm.add(14, 12, 13)
    asm.ldr_d_reg_lsl3(1, 21, 14)  # XtX_inv[r][c]
    asm.add(15, 24, 13)
    asm.mul(15, 15, 25)
    asm.add(15, 15, 10)
    asm.ldr_d_reg_lsl3(2, 20, 15)  # G[x_start+c][b]
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(13, 13, 1)
    asm.b("_schur_c")
    asm.label("_schur_r_done")
    asm.mul(14, 9, 25)
    asm.add(14, 14, 24)
    asm.add(14, 14, 11)
    asm.ldr_d_reg_lsl3(1, 20, 14)  # G[a][x_start+r]
    asm.fmadd_d(4, 1, 0, 4)
    asm.add_imm(11, 11, 1)
    asm.b("_schur_r")

    asm.label("_schur_store")
    asm.mul(14, 9, 25)
    asm.add(14, 14, 10)
    asm.ldr_d_reg_lsl3(0, 20, 14)
    asm.fsub_d(0, 0, 4)
    asm.movz(15, 3)
    asm.mul(14, 9, 15)
    asm.add(14, 14, 10)
    asm.str_d_reg_lsl3(0, 22, 14)
    asm.mul(14, 10, 15)
    asm.add(14, 14, 9)
    asm.str_d_reg_lsl3(0, 22, 14)
    asm.add_imm(10, 10, 1)
    asm.b("_schur_b")
    asm.label("_schur_a_next")
    asm.add_imm(9, 9, 1)
    asm.b("_schur_a")

    asm.label("_schur_done")
    asm.ldr_d(16, 22, 0)  # S_YY
    asm.ldr_d(17, 22, 8)  # S_YD
    asm.ldr_d(18, 22, 16)  # S_YW
    asm.ldr_d(19, 22, 32)  # S_DD
    asm.ldr_d(20, 22, 40)  # S_DW
    asm.ldr_d(21, 22, 64)  # S_WW

    asm.str_d(16, STATE, WS_S_YY)
    asm.str_d(17, STATE, WS_S_YD)
    asm.str_d(18, STATE, WS_S_YW)
    asm.str_d(19, STATE, WS_S_DD)
    asm.str_d(20, STATE, WS_S_DW)
    asm.str_d(21, STATE, WS_S_WW)

    # Check S_WW > 0 and |S_DW| > 1e-14 * sqrt(S_DD * S_WW)
    asm.fcmp_d_zero(21)
    asm.b_cond("gt", "_sww_ok")
    emit_exit(asm, 6)
    asm.label("_sww_ok")
    asm.fmul_d(0, 19, 21)
    asm.fsqrt_d(0, 0)
    asm.ldr_d_lit(1, "k_eps_piv")
    asm.fmul_d(0, 0, 1)
    asm.fabs_d(1, 20)
    asm.fcmp_d(1, 0)
    asm.b_cond("gt", "_sdw_ok")
    emit_exit(asm, 6)

    asm.label("_sdw_ok")
    asm.fdiv_d(22, 20, 21)  # pi_hat
    asm.fmul_d(0, 22, 22)
    asm.fmsub_d(23, 0, 21, 19)  # rss_fs = S_DD - pi_hat^2 * S_WW
    asm.fdiv_d(24, 18, 21)  # gamma_hat
    asm.fmul_d(0, 24, 24)
    asm.fmsub_d(25, 0, 21, 16)  # rss_rf = S_YY - gamma_hat^2 * S_WW
    asm.fdiv_d(26, 18, 20)  # iv_est = S_YW / S_DW

    # rss_iv = S_YY - 2*iv_est*S_YD + iv_est^2*S_DD
    asm.ldr_d_lit(0, "k_two")
    asm.fmul_d(0, 0, 26)
    asm.fmsub_d(27, 0, 17, 16)
    asm.fmul_d(1, 26, 26)
    asm.fmadd_d(27, 1, 19, 27)  # rss_iv

    # AR at tau0
    asm.ldr_d(28, STATE, WS_TAU0)
    asm.ldr_d_lit(0, "k_two")
    asm.fmul_d(0, 0, 28)
    asm.fmsub_d(1, 0, 17, 16)
    asm.fmul_d(2, 28, 28)
    asm.fmadd_d(1, 2, 19, 1)  # S_YY_0
    asm.fmsub_d(2, 28, 20, 18)  # S_YW_0
    asm.fdiv_d(29, 2, 21)  # g0
    asm.fmul_d(3, 29, 29)
    asm.fmsub_d(30, 3, 21, 1)  # rss0

    # Check all rss > 0
    for lbl_i, dreg in enumerate((23, 25, 27, 30)):
        asm.fcmp_d_zero(dreg)
        ok_l = f"_iv_rss_ok_{lbl_i}"
        asm.b_cond("gt", ok_l)
        emit_exit(asm, 6)
        asm.label(ok_l)

    asm.ldr(9, STATE, WS_DOF)
    asm.ucvtf_d_x(31, 9)  # dof_f
    asm.fmul_d(0, 31, 21)  # dof * S_WW

    asm.fdiv_d(1, 23, 0)
    asm.fsqrt_d(1, 1)
    asm.fdiv_d(1, 22, 1)  # t_fs
    asm.fmul_d(1, 1, 1)  # iv_fs_f

    asm.fdiv_d(2, 25, 0)
    asm.fsqrt_d(2, 2)
    asm.fdiv_d(2, 24, 2)  # t_rf

    asm.fdiv_d(3, 27, 31)
    asm.fsqrt_d(3, 3)
    asm.fsqrt_d(4, 21)
    asm.fmul_d(3, 3, 4)
    asm.fabs_d(4, 20)
    asm.fdiv_d(3, 3, 4)  # iv_se

    asm.fdiv_d(4, 30, 0)
    asm.fsqrt_d(4, 4)  # se0
    asm.fdiv_d(5, 29, 4)  # t_ar0

    # Write IV scalars directly to OUT_BUF
    asm.ldr(20, STATE, WS_OUT_PTR)
    asm.str_d(26, 20, OUT_IV_EST)
    asm.str_d(3, 20, OUT_IV_SE)
    asm.str_d(1, 20, OUT_IV_FS_F)
    asm.str_d(24, 20, OUT_IV_RF_EST)
    asm.str_d(2, 20, OUT_IV_RF_T)

    # iv_rv_q, iv_rv_qa, iv_ext_r2wx
    asm.fsqrt_d(6, 31)  # sqrt(dof)
    # IV RV uses the AR regression at (1-q)*IV, capped by first-stage RV.
    # The separately requested tau0 still defines the AR contour.
    asm.ldr_d(7, STATE, WS_Q)
    asm.ldr_d_lit(8, "k_one")
    asm.fsub_d(8, 8, 7)
    asm.fmul_d(8, 8, 26)
    asm.fmsub_d(9, 8, 20, 18)
    asm.fmul_d(10, 8, 8)
    asm.fmadd_d(10, 10, 19, 16)
    asm.fmsub_d(10, 8, 17, 10)
    asm.fmsub_d(10, 8, 17, 10)
    asm.fmul_d(10, 10, 21)
    asm.fmsub_d(10, 9, 9, 10)
    asm.fsqrt_d(10, 10)
    asm.fabs_d(9, 9)
    asm.fdiv_d(8, 9, 10)
    asm.fsqrt_d(1, 1)
    asm.fdiv_d(1, 1, 6)
    asm.fmin_d(8, 8, 1)
    asm.fmov_d(0, 8)
    asm.bl("_rv_from_f")
    asm.str_d(0, 20, OUT_IV_RV_Q)

    asm.ldr_d(7, STATE, WS_F_CRIT)
    _rv_alpha(asm, 8, 7)
    asm.str_d(0, 20, OUT_IV_RV_QA)

    asm.fmul_d(0, 8, 8)
    asm.ldr_d_lit(1, "k_one")
    asm.fadd_d(1, 1, 0)
    asm.fdiv_d(0, 0, 1)
    asm.str_d(0, 20, OUT_IV_EXT_R2WX)

    # Precompute IV grid & AR CI constants
    asm.str_d(27, STATE, WS_RSS_IV)
    asm.str_d(29, STATE, WS_G0)
    asm.str_d(4, STATE, WS_SE0)

    asm.ldr_d(0, STATE, WS_S_DW)
    asm.ldr_d(1, STATE, WS_S_WW)
    asm.fmul_d(2, 0, 0)
    asm.fdiv_d(2, 2, 1)  # dw2_w
    asm.str_d(2, STATE, WS_DW2_W)
    asm.fmul_d(3, 2, 27)  # q_num = dw2_w * rss_iv
    asm.str_d(3, STATE, WS_Q_NUM)

    asm.ldr_d(7, STATE, WS_S_YW)
    asm.fmul_d(7, 7, 0)
    asm.fdiv_d(7, 7, 1)  # ywdw_w
    asm.str_d(7, STATE, WS_YWDW_W)

    asm.ldr_d(8, STATE, WS_S_DD)
    asm.ldr_d(9, STATE, WS_S_YY)
    asm.ldr_d(10, STATE, WS_S_YD)
    asm.fmul_d(11, 8, 9)
    asm.fmsub_d(11, 10, 10, 11)  # q_det
    asm.str_d(11, STATE, WS_Q_DET)

    # Exact unconfounded AR CI
    asm.ldr(9, STATE, WS_IN_PTR)
    asm.ldr_d(12, 9, 112)
    asm.fcmp_d_zero(12)
    asm.b_cond("gt", "_ar_tc_set")
    asm.ldr_d(12, STATE, WS_TCRIT)
    asm.label("_ar_tc_set")
    asm.fdiv_d(12, 12, 6)  # c_ci = t_crit / sqrt(dof)
    asm.fmul_d(12, 12, 12)  # c2
    asm.ldr_d_lit(13, "k_one")
    asm.fadd_d(14, 13, 12)  # 1 + c2
    asm.fmul_d(15, 14, 2)
    asm.fmsub_d(15, 12, 8, 15)  # A_ci
    asm.fmul_d(16, 14, 7)
    asm.fmsub_d(16, 12, 10, 16)  # H_ci
    asm.fmul_d(17, 14, 3)
    asm.fmsub_d(17, 12, 11, 17)
    asm.fmul_d(17, 12, 17)  # disc_half_ci

    asm.fcmp_d_zero(15)
    asm.b_cond("le", "_ar_ci_unb")
    asm.fcmp_d_zero(17)
    asm.b_cond("lt", "_ar_ci_unb")
    asm.movz(9, 1)
    asm.str(9, 20, OUT_IV_AR_BOUNDED)
    asm.fsqrt_d(17, 17)
    asm.fsub_d(0, 16, 17)
    asm.fdiv_d(0, 0, 15)
    asm.str_d(0, 20, OUT_IV_AR_CI_LO)
    asm.fadd_d(0, 16, 17)
    asm.fdiv_d(0, 0, 15)
    asm.str_d(0, 20, OUT_IV_AR_CI_HI)
    asm.b("_iv_grid_prep")

    asm.label("_ar_ci_unb")
    asm.str(XZR, 20, OUT_IV_AR_BOUNDED)
    asm.ldr_d_lit(0, "k_qnan_u64")
    asm.str_d(0, 20, OUT_IV_AR_CI_LO)
    asm.str_d(0, 20, OUT_IV_AR_CI_HI)

    # sign_g0, bias0_scale, se0_scale_adj
    asm.label("_iv_grid_prep")
    asm.ldr_d_lit(0, "k_one")
    asm.fcmp_d_zero(29)
    asm.b_cond("ge", "_sg0_pos")
    asm.fneg_d(0, 0)
    asm.label("_sg0_pos")
    asm.str_d(0, STATE, WS_SIGN_G0)

    asm.fmul_d(1, 4, 6)  # se0 * sqrt(dof)
    asm.str_d(1, STATE, WS_BIAS0_SCALE)
    asm.ldr(9, STATE, WS_DOF)
    asm.sub_imm(9, 9, 1)
    asm.ucvtf_d_x(2, 9)
    asm.fsqrt_d(2, 2)
    asm.fdiv_d(2, 6, 2)
    asm.fmul_d(2, 4, 2)
    asm.str_d(2, STATE, WS_SE0_SCALE_ADJ)

    # IV contour grids start right after OLS grids (x26 from Stage 6!)
    # Recompute exact base from OUT_PTR + 288 + K_b*80 + 3*M_g^2*8
    asm.ldr(22, STATE, WS_MG)
    asm.mul(23, 22, 22)
    asm.lsl_imm(23, 23, 3)  # grid_bytes
    asm.ldr(9, STATE, WS_KB)
    asm.movz(10, 80)
    asm.mul(9, 9, 10)
    asm.add_imm(9, 9, OUT_HDR_SIZE)
    asm.add(9, 20, 9)
    asm.add(9, 9, 23)
    asm.add(9, 9, 23)
    asm.add(24, 9, 23)  # p_ar_t
    asm.add(25, 24, 23)  # p_est_lo
    asm.add(26, 25, 23)  # p_est_hi

    # Broadcast IV grid constants into NEON V16..V28
    asm.ldr_d(0, STATE, WS_G_STEP)
    asm.dup_2d_elem0(16, 0)
    asm.ldr_q_lit(17, "v_one")
    asm.ldr_d(0, STATE, WS_G0)
    asm.dup_2d_elem0(18, 0)
    asm.ldr_d(0, STATE, WS_BIAS0_SCALE)
    asm.ldr_d(1, STATE, WS_SIGN_G0)
    asm.fmul_d(0, 0, 1)
    asm.dup_2d_elem0(19, 0)
    asm.ldr_d(0, STATE, WS_SE0_SCALE_ADJ)
    asm.dup_2d_elem0(20, 0)
    asm.ldr_d(0, STATE, WS_DW2_W)
    asm.dup_2d_elem0(21, 0)
    asm.ldr_d(0, STATE, WS_S_DD)
    asm.dup_2d_elem0(22, 0)
    asm.ldr_d(0, STATE, WS_YWDW_W)
    asm.dup_2d_elem0(23, 0)
    asm.ldr_d(0, STATE, WS_S_YD)
    asm.dup_2d_elem0(24, 0)
    asm.ldr_d(0, STATE, WS_Q_NUM)
    asm.dup_2d_elem0(25, 0)
    asm.ldr_d(0, STATE, WS_Q_DET)
    asm.dup_2d_elem0(26, 0)
    asm.ldr_q_lit(27, "v_two")
    asm.ldr_q_lit(28, "v_qnan_u64")

    asm.movz(9, 0)  # i = 0
    asm.label("_ivg_i")
    asm.cmp(9, 22)
    asm.b_cond("ge", "_timer_stop")
    asm.ucvtf_d_x(0, 9)
    asm.ldr_d(1, STATE, WS_G_STEP)
    asm.fmul_d(0, 0, 1)  # r2w
    asm.ldr_d_lit(3, "k_one")
    asm.fsub_d(2, 3, 0)
    asm.fdiv_d(2, 3, 2)  # inv_1mr2w
    asm.fmul_d(0, 0, 2)
    asm.dup_2d_elem0(29, 0)  # v29 = r2w * inv_1mr2w
    asm.dup_2d_elem0(30, 2)  # v30 = inv_1mr2w

    _ws_addr(asm, 11, OFF_AUG)
    asm.fsqrt_d(13, 0)
    asm.fsqrt_d(14, 2)
    asm.dup_2d_elem0(14, 14)
    asm.dup_2d_elem0(15, 13)
    asm.ldr_q_lit(31, "v_step_idx")  # v31 = [0.0, 1.0]
    asm.lsr_imm(10, 22, 1)
    asm.cbz(10, "_ivg_j_tail")
    asm.label("_ivg_j_vec")
    asm.fmul_2d(0, 31, 16)  # v0 = r2y
    asm.fmul_2d(1, 0, 29)  # v1 = c2_g
    asm.ldp_q_post(2, 4, 11, 32)
    asm.fmul_2d(2, 2, 15)
    asm.orr_v16b(3, 18, 18)
    asm.fmls_2d(3, 19, 2)
    asm.fmul_2d(4, 4, 14)
    asm.fmul_2d(4, 20, 4)
    asm.fdiv_2d(3, 3, 4)
    asm.str_q_post(3, 24, 16)

    # 2SLS bounds: A_g, H_g, disc_half_g
    asm.fadd_2d(5, 17, 1)  # 1 + c2_g
    asm.fmul_2d(6, 5, 21)
    asm.fmls_2d(6, 1, 22)  # v6 = A_g
    asm.fmul_2d(7, 5, 23)
    asm.fmls_2d(7, 1, 24)  # v7 = H_g
    asm.fmul_2d(8, 5, 25)
    asm.fmls_2d(8, 1, 26)
    asm.fmul_2d(8, 1, 8)  # v8 = disc_half_g

    # Mask valid = (A_g > 0) & (disc_half_g >= 0)
    asm.movi_2d_zero(9)
    asm.fcmgt_2d(10, 6, 9)  # A_g > 0
    asm.fcmge_2d(11, 8, 9)  # disc_half_g >= 0
    asm.and_v16b(10, 10, 11)  # v10 = valid mask

    # Clamp negative disc_half_g before fsqrt to avoid NaN propagation before select
    asm.fmax_2d(8, 8, 9)
    asm.fsqrt_2d(8, 8)
    asm.fsub_2d(11, 7, 8)
    asm.fdiv_2d(11, 11, 6)  # lo_cand
    asm.fadd_2d(12, 7, 8)
    asm.fdiv_2d(12, 12, 6)  # hi_cand

    asm.orr_v16b(13, 10, 10)
    asm.bsl_16b(13, 11, 28)  # valid ? lo_cand : NaN
    asm.bsl_16b(10, 12, 28)  # valid ? hi_cand : NaN
    asm.str_q_post(13, 25, 16)
    asm.str_q_post(10, 26, 16)

    asm.fadd_2d(31, 31, 27)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_ivg_j_vec")

    asm.label("_ivg_j_tail")
    asm.tbz(22, 0, "_ivg_i_next")
    asm.fmul_d(0, 31, 16)
    asm.fmul_d(1, 0, 29)
    asm.fsqrt_d(2, 1)
    asm.fmsub_d(3, 19, 2, 18)
    asm.fsub_d(4, 17, 0)
    asm.fmul_d(4, 4, 30)
    asm.fsqrt_d(4, 4)
    asm.fmul_d(4, 20, 4)
    asm.fdiv_d(3, 3, 4)
    asm.str_d_post(3, 24, 8)

    asm.fadd_d(5, 17, 1)
    asm.fmul_d(6, 5, 21)
    asm.fmsub_d(6, 1, 22, 6)  # A_g
    asm.fmul_d(7, 5, 23)
    asm.fmsub_d(7, 1, 24, 7)  # H_g
    asm.fmul_d(8, 5, 25)
    asm.fmsub_d(8, 1, 26, 8)
    asm.fmul_d(8, 1, 8)  # disc_half_g

    asm.fcmp_d_zero(6)
    asm.b_cond("le", "_ivg_tail_nan")
    asm.fcmp_d_zero(8)
    asm.b_cond("lt", "_ivg_tail_nan")
    asm.fsqrt_d(8, 8)
    asm.fsub_d(11, 7, 8)
    asm.fdiv_d(11, 11, 6)
    asm.fadd_d(12, 7, 8)
    asm.fdiv_d(12, 12, 6)
    asm.str_d_post(11, 25, 8)
    asm.str_d_post(12, 26, 8)
    asm.b("_ivg_i_next")

    asm.label("_ivg_tail_nan")
    asm.str_d_post(28, 25, 8)
    asm.str_d_post(28, 26, 8)

    asm.label("_ivg_i_next")
    asm.add_imm(9, 9, 1)
    asm.b("_ivg_i")

    # ---------------- Timer Stop & Populate Output Header ----------------
    asm.label("_timer_stop")
    asm.isb()
    asm.mrs_cntvct(9)
    asm.ldr(10, STATE, WS_T0)
    asm.sub(9, 9, 10)

    asm.ldr(20, STATE, WS_OUT_PTR)
    asm.mov_imm64(0, MAGIC_OUT)
    asm.str(0, 20, OUT_MAGIC)
    for ws_off, out_off in (
        (WS_N, OUT_N),
        (WS_KX, OUT_KX),
        (WS_KB, OUT_KB),
        (WS_MG, OUT_MG),
        (WS_HAS_IV, OUT_HAS_IV),
        (WS_DOF, OUT_DOF),
    ):
        asm.ldr(0, STATE, ws_off)
        asm.str(0, 20, out_off)
    asm.str(9, 20, OUT_TICKS)
    asm.ldr(0, STATE, WS_FREQ)
    asm.str(0, 20, OUT_CNTFRQ)
    asm.str(XZR, 20, OUT_RESERVED)

    # Zero IV scalar header fields if has_iv == 0
    asm.ldr(9, STATE, WS_HAS_IV)
    asm.cbnz(9, "_copy_ols_hdr")
    asm.str(XZR, 20, OUT_IV_AR_BOUNDED)
    for off in range(OUT_IV_EST, OUT_IV_EXT_R2WX + 8, 8):
        asm.str(XZR, 20, off)

    asm.label("_copy_ols_hdr")
    for ws_off, out_off in (
        (WS_OLS_EST, OUT_OLS_EST),
        (WS_OLS_SE, OUT_OLS_SE),
        (WS_OLS_T, OUT_OLS_T),
        (WS_PARTIAL_R2, OUT_PARTIAL_R2),
        (WS_R2_FULL, OUT_R2_FULL),
        (WS_R2_SHORT, OUT_R2_SHORT),
        (WS_BETA_SHORT, OUT_BETA_SHORT),
        (WS_R2_DX, OUT_R2_DX),
        (WS_RV_Q, OUT_RV_Q),
        (WS_RV_QA, OUT_RV_QA),
        (WS_EXTREME_R2DZ, OUT_EXTREME_R2DZ),
        (WS_OSTER_RMAX_EFF, OUT_OSTER_RMAX_EFF),
        (WS_OSTER_DELTA_STAR, OUT_OSTER_DELTA_STAR),
        (WS_OSTER_BETA_STAR, OUT_OSTER_BETA_STAR),
        (WS_OSTER_BETA_APPROX, OUT_OSTER_BETA_APPROX),
    ):
        asm.ldr(0, STATE, ws_off)
        asm.str(0, 20, out_off)

    # Write output file via raw XNU syscall
    asm.ldr(0, STATE, WS_OUT_PATH_PTR)
    asm.mov(1, 20)
    asm.ldr(2, STATE, WS_OUT_BYTES)
    asm.bl("_write_file")

    # Cleanup mmap allocations and exit 0
    asm.ldr(0, STATE, WS_IN_PTR)
    asm.ldr(1, STATE, WS_IN_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)
    asm.mov(0, STATE)
    asm.ldr(1, STATE, WS_WS_TOTAL_BYTES)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)
    emit_exit(asm, 0)

    # ---------------- Subroutines ----------------
    _emit_sub_rv_from_f(asm)
    _emit_sub_invert_matrix(asm)
    _emit_sub_eval_and_bisect_cubic(asm)
    emit_open_lseek_mmap_ro_subroutine(asm, "_open_mmap_ro")
    emit_write_file_subroutine(asm, "_write_file")

    raw_bytes, code_len = asm.assemble()
    return emit_macho_arm64(raw_bytes, code_len, out_path, identifier="silicon_sensemakr")


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit raw ARM64+NEON Mach-O sensemakr binary")
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=ROOT / "build" / "silicon_sensemakr",
        help="Output Mach-O binary path",
    )
    args = parser.parse_args()
    info = build_sensemakr_kernel(args.out)
    print(
        f"Emitted {info['binary']}: {info['total_bytes']} bytes "
        f"({info['instruction_count']} instructions, sha256={info['sha256'][:16]}...)"
    )


if __name__ == "__main__":
    main()
