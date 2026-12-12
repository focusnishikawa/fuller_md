// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2025, Takeshi Nishikawa
/*===========================================================================
  mncore2/mm_lj_kernel.c
  MN-Core 2 MNCL カーネル: [4] 分子力学 (MMMD) 版の LJ 分子間力 (原子ごとの力)

  ビルド (SDK 0.6 コンテナ内):
    [4] MMMD  : mnclc mm_lj_kernel.c -e mm_lj -o mm_lj_n60_p4.bin \
                  --cflags "-I/opt/pfn/pfcomp/mncl/include -DNATOM=60 -DNPASS=4"
    [5] AIREBO: 上に -DSIGMA_LJ=3.40 -DEPS_LJ=2.84e-3 -DRC2N=<nextafter((3*3.40)^2,+inf)>
                -DFULLVIR=1 を加えて ab_lj_n60_p4.bin を作る (Build_fuller_mncore2.sh 参照)
  データ配置は mm_layout.hpp (flat=false) 参照。1 回の起動で NPASS x 256 unit。

  ペア (a,b) の計算は元コード (fuller_LJ_npt_mmmd_serial_omp_acc.cpp の 5. LJ) と同じ:
    r2 > RCUT2 なら除外, r2 < 0.25 なら 0.25 に置換,
    fm = 24ε(2 sr12 - sr6)/r2,  E = 4ε(sr12 - sr6),  F_a -= fm*dx,  W_kk += dk*fm*dk
  除外は分岐せず 0/1 マスク m で行う:
    m_r = clamp((RC2N - r2) * 1e20, 0, 1)   RC2N = nextafter(RCUT^2, +inf)
          (r2 <= RCUT^2 で必ず 1, それより大きい倍精度値で 0)
    m_i = clamp((X - Y + 0.5) * 2, 0, 1)   (X, Y は整数値: 近傍リスト打ち切りの再現)
===========================================================================*/
#include "mncl/device/mncore2.h"

#ifndef NATOM
#define NATOM 60
#endif
#ifndef NPASS
#define NPASS 1
#endif

#define NB_LW (NATOM * 16)
#define NBCH ((NB_LW + 31) / 32)
#define A_LW (4 * 2048)
#define B_LW (NBCH * 256)
#define L2B_IN (A_LW + B_LW)
#define PASS_IN (2 * L2B_IN)
#ifndef FULLVIR
#define FULLVIR 0
#endif
#define NS (FULLVIR ? 8 : 5)
#define OUT_L1 (3 * 256 + NS * 16)
#define OUT_CH ((OUT_L1 + 31) / 32)
#define L2B_OUT (OUT_CH * 256)
#define PASS_OUT (2 * L2B_OUT)

#ifndef SIGMA_LJ
#define SIGMA_LJ 3.431
#endif
#ifndef EPS_LJ
#define EPS_LJ 2.635e-3
#endif
#ifndef RC2N
#define RC2N 0x1.a7c88ca3e7d13p+6 /* nextafter((3*3.431)^2, +inf) */
#endif
#define sigma_LJ SIGMA_LJ
#define eps_LJ EPS_LJ
#define V4(x) ((f64x4){(x), (x), (x), (x)})

NO_MANGLING void mm_lj(DRAM const f64* in, DRAM f64* out) {
  L2BM f64* l2a = __builtin_l2bm_malloc(A_LW);
  L2BM f64* l2b = __builtin_l2bm_malloc(B_LW);
  L2BM f64* l2o = __builtin_l2bm_malloc(L2B_OUT);
  L1BM f64* l1a = __builtin_l1bm_malloc(4 * 256);
  L1BM f64* l1b = __builtin_l1bm_malloc(NBCH * 32);
  L1BM f64* l1o = __builtin_l1bm_malloc(OUT_CH * 32);

  const f64x4 rc2 = V4(RC2N), sig2 = V4(sigma_LJ * sigma_LJ);
  const f64x4 ne24 = V4(-24.0 * eps_LJ), e4 = V4(4.0 * eps_LJ), e24 = V4(24.0 * eps_LJ);
  const f64x4 one = V4(1.0), two = V4(2.0), big = V4(1e20), q25 = V4(0.25), half = V4(0.5);
  const f64x4 zero = __builtin_dzerox4();

  for (int p = 0; p < NPASS; p++) {
    /* --- DRAM → L2BM → L1BM --- */
    DRAM const f64* src = in + p * PASS_IN;
    __builtin_dram_punicast_l2bm_0(src, l2a, A_LW / 16);
    __builtin_dram_punicast_l2bm_1(src + L2B_IN, l2a, A_LW / 16);
    __builtin_dram_punicast_l2bm_0(src + A_LW, l2b, B_LW / 16);
    __builtin_dram_punicast_l2bm_1(src + L2B_IN + A_LW, l2b, B_LW / 16);
    for (int k = 0; k < 4; k++)
      for (int i = 0; i < 8; i++)
        __builtin_l2bm_distribute(l2a + k * 2048 + i * 256, l1a + k * 256 + i * 32);
    for (int i = 0; i < NBCH; i++)
      __builtin_l2bm_distribute(l2b + i * 256, l1b + i * 32);

    /* --- レーン原子 ra と打ち切り値 X --- */
    f64x4 ax, ay, az, xl;
    __builtin_l1bm_distribute(l1a, (void*)&ax);
    __builtin_l1bm_distribute(l1a + 256, (void*)&ay);
    __builtin_l1bm_distribute(l1a + 512, (void*)&az);
    __builtin_l1bm_distribute(l1a + 768, (void*)&xl);

    f64x4 sfx = zero, sfy = zero, sfz = zero, se = zero, sm = zero;
    f64x4 wxx = zero, wyy = zero, wzz = zero;
#if FULLVIR
    f64x4 wxy = zero, wxz = zero, wyz = zero;
#endif

    for (int b = 0; b < NATOM; b++) {
      f64x4 bx, by, bz, yb;
      __builtin_l1bm_broadcast_pe(l1b + (b * 4 + 0) * 4, (void*)&bx);
      __builtin_l1bm_broadcast_pe(l1b + (b * 4 + 1) * 4, (void*)&by);
      __builtin_l1bm_broadcast_pe(l1b + (b * 4 + 2) * 4, (void*)&bz);
      __builtin_l1bm_broadcast_pe(l1b + (b * 4 + 3) * 4, (void*)&yb);
      f64x4 dx = bx - ax, dy = by - ay, dz = bz - az;
      f64x4 r2 = dx * dx + dy * dy + dz * dz;
      f64x4 mr = __builtin_dfminx4(one, __builtin_dfmaxx4(zero, (rc2 - r2) * big));
      f64x4 mi = __builtin_dfminx4(one, __builtin_dfmaxx4(zero, (xl - yb + half) * two));
      f64x4 m = mr * mi;
      f64x4 ri2 = one / __builtin_dfmaxx4(r2, q25);
      f64x4 sr2 = sig2 * ri2;
      f64x4 sr6 = sr2 * sr2 * sr2;
      f64x4 sr12 = sr6 * sr6;
      f64x4 fm = m * ((two * sr12 - sr6) * ri2);
      f64x4 fx = fm * dx, fy = fm * dy, fz = fm * dz;
      sfx += fx;
      sfy += fy;
      sfz += fz;
      se += m * (sr12 - sr6);
      sm += m;
      wxx += dx * fx;
      wyy += dy * fy;
      wzz += dz * fz;
#if FULLVIR
      wxy += dx * fy;
      wxz += dx * fz;
      wyz += dy * fz;
#endif
    }
    f64x4 Fx = ne24 * sfx, Fy = ne24 * sfy, Fz = ne24 * sfz;
    f64x4 E = e4 * se, Wxx = e24 * wxx, Wyy = e24 * wyy, Wzz = e24 * wzz;

    /* --- レーンごとの力 → L1BM, 部分和は MAB 方向縮約 → L2BM → DRAM --- */
    __builtin_l1bm_gather((const void*)&Fx, l1o + 0 * 256);
    __builtin_l1bm_gather((const void*)&Fy, l1o + 1 * 256);
    __builtin_l1bm_gather((const void*)&Fz, l1o + 2 * 256);
    __builtin_l1bm_dreduce_add(E, l1o + 768 + 0 * 16);
    __builtin_l1bm_dreduce_add(sm, l1o + 768 + 1 * 16);
    __builtin_l1bm_dreduce_add(Wxx, l1o + 768 + 2 * 16);
    __builtin_l1bm_dreduce_add(Wyy, l1o + 768 + 3 * 16);
    __builtin_l1bm_dreduce_add(Wzz, l1o + 768 + 4 * 16);
#if FULLVIR
    f64x4 Wxy = e24 * wxy, Wxz = e24 * wxz, Wyz = e24 * wyz;
    __builtin_l1bm_dreduce_add(Wxy, l1o + 768 + 5 * 16);
    __builtin_l1bm_dreduce_add(Wxz, l1o + 768 + 6 * 16);
    __builtin_l1bm_dreduce_add(Wyz, l1o + 768 + 7 * 16);
#endif
    for (int i = 0; i < OUT_CH; i++)
      __builtin_l2bm_gather(l1o + i * 32, l2o + i * 256);
    __builtin_dram_punicast_upload_0(l2o, out + p * PASS_OUT, L2B_OUT);
    __builtin_dram_punicast_upload_1(l2o, out + p * PASS_OUT + L2B_OUT, L2B_OUT);
  }
}
