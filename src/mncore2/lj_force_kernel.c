// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2025, Takeshi Nishikawa
/*===========================================================================
  mncore2/lj_force_kernel.c
  MN-Core 2 用 LJ 剛体分子間力カーネル (MNCL C 版, 倍精度)

  コンパイル (SDK 0.6 の mnclc):
    mnclc lj_force_kernel.c -e lj_force -o lj_force_n60_p4.bin \
      --cflags "-I/opt/pfn/pfcomp/mncl/include -DNATOM=60 -DNPASS=4"

  1 回の起動で NPASS パス x 256 unit を処理する。データ配置は lj_layout.hpp 参照。
  MN-Core 2 には分岐が無いため、カットオフ判定は算術マスク
      m = min(1, max(0, (rc^2 - r^2) * 1e20))    (r^2 の ulp >> 1e-20 なので厳密に 0/1)
  で行い、r^2 < 0.25 のクランプは max で表す (元コードと同じ式)。
  除算 1/r^2 は mnclc が rsqrt 初期値 + Newton 法 (倍精度丸め) に展開する。
===========================================================================*/
#include "mncl/device/mncore2.h"

#ifndef NATOM
#define NATOM 60
#endif
#ifndef NPASS
#define NPASS 1
#endif

#define NB_LW (NATOM * 12)
#define NBCH ((NB_LW + 31) / 32)
#define A_LW (3 * 2048)
#define B_LW (NBCH * 256)
#define L2B_IN (A_LW + B_LW)
#define PASS_IN (2 * L2B_IN)
#define NQ 14
#define OUT_CH ((NQ * 16 + 31) / 32)
#define L2B_OUT (OUT_CH * 256)
#define PASS_OUT (2 * L2B_OUT)

/* 元コードと同一の定数式 */
#define sigma_LJ 3.431
#define eps_LJ 2.635e-3
#define RCUT (3.0 * sigma_LJ)
#define V4(x) ((f64x4){(x), (x), (x), (x)})

NO_MANGLING void lj_force(DRAM const f64* in, DRAM f64* out) {
  L2BM f64* l2a = __builtin_l2bm_malloc(A_LW);
  L2BM f64* l2b = __builtin_l2bm_malloc(B_LW);
  L2BM f64* l2o = __builtin_l2bm_malloc(L2B_OUT);
  L1BM f64* l1a = __builtin_l1bm_malloc(3 * 256);
  L1BM f64* l1b = __builtin_l1bm_malloc(NBCH * 32);
  L1BM f64* l1o = __builtin_l1bm_malloc(OUT_CH * 32);

  const f64x4 rc2 = V4(RCUT * RCUT), sig2 = V4(sigma_LJ * sigma_LJ);
  const f64x4 e24 = V4(24.0 * eps_LJ), e4 = V4(4.0 * eps_LJ);
  const f64x4 one = V4(1.0), two = V4(2.0), big = V4(1e20), q25 = V4(0.25);
  const f64x4 zero = __builtin_dzerox4();

  for (int p = 0; p < NPASS; p++) {
    /* --- DRAM → L2BM → L1BM --- */
    DRAM const f64* src = in + p * PASS_IN;
    __builtin_dram_punicast_l2bm_0(src, l2a, A_LW / 16);
    __builtin_dram_punicast_l2bm_1(src + L2B_IN, l2a, A_LW / 16);
    __builtin_dram_punicast_l2bm_0(src + A_LW, l2b, B_LW / 16);
    __builtin_dram_punicast_l2bm_1(src + L2B_IN + A_LW, l2b, B_LW / 16);
    for (int k = 0; k < 3; k++)
      for (int i = 0; i < 8; i++)
        __builtin_l2bm_distribute(l2a + k * 2048 + i * 256, l1a + k * 256 + i * 32);
    for (int i = 0; i < NBCH; i++)
      __builtin_l2bm_distribute(l2b + i * 256, l1b + i * 32);

    /* --- lane 自身の原子座標 ra --- */
    f64x4 ax, ay, az;
    __builtin_l1bm_distribute(l1a, (void*)&ax);
    __builtin_l1bm_distribute(l1a + 256, (void*)&ay);
    __builtin_l1bm_distribute(l1a + 512, (void*)&az);

    f64x4 sfx = zero, sfy = zero, sfz = zero, se = zero, sm = zero;
    f64x4 wxx = zero, wyy = zero, wzz = zero, wxy = zero, wxz = zero, wyz = zero;

    /* --- j 側原子 b を全 PE へブロードキャストしながら 60x60 (or natom^2) 対を計算 --- */
    for (int b = 0; b < NATOM; b++) {
      f64x4 bx, by, bz;
      __builtin_l1bm_broadcast_pe(l1b + (b * 3 + 0) * 4, (void*)&bx);
      __builtin_l1bm_broadcast_pe(l1b + (b * 3 + 1) * 4, (void*)&by);
      __builtin_l1bm_broadcast_pe(l1b + (b * 3 + 2) * 4, (void*)&bz);
      f64x4 dx = bx - ax, dy = by - ay, dz = bz - az;
      f64x4 r2 = dx * dx + dy * dy + dz * dz;
      f64x4 m = __builtin_dfminx4(one, __builtin_dfmaxx4(zero, (rc2 - r2) * big));
      f64x4 ri2 = one / __builtin_dfmaxx4(r2, q25);
      f64x4 sr2 = sig2 * ri2;
      f64x4 sr6 = sr2 * sr2 * sr2;
      f64x4 sr12 = sr6 * sr6;
      f64x4 fm = m * (e24 * (two * sr12 - sr6) * ri2);
      f64x4 fx = fm * dx, fy = fm * dy, fz = fm * dz;
      sfx += fx;
      sfy += fy;
      sfz += fz;
      se += m * (e4 * (sr12 - sr6));
      sm += m;
      wxx += dx * fx;
      wyy += dy * fy;
      wzz += dz * fz;
      wxy += dx * fy;
      wxz += dx * fz;
      wyz += dy * fz;
    }
    f64x4 Fx = zero - sfx, Fy = zero - sfy, Fz = zero - sfz;
    f64x4 Tx = ay * Fz - az * Fy, Ty = az * Fx - ax * Fz, Tz = ax * Fy - ay * Fx;

    /* --- MAB 方向縮約 (L1BM) → L2BM → DRAM --- */
    __builtin_l1bm_dreduce_add(Fx, l1o + 0 * 16);
    __builtin_l1bm_dreduce_add(Fy, l1o + 1 * 16);
    __builtin_l1bm_dreduce_add(Fz, l1o + 2 * 16);
    __builtin_l1bm_dreduce_add(Tx, l1o + 3 * 16);
    __builtin_l1bm_dreduce_add(Ty, l1o + 4 * 16);
    __builtin_l1bm_dreduce_add(Tz, l1o + 5 * 16);
    __builtin_l1bm_dreduce_add(se, l1o + 6 * 16);
    __builtin_l1bm_dreduce_add(sm, l1o + 7 * 16);
    __builtin_l1bm_dreduce_add(wxx, l1o + 8 * 16);
    __builtin_l1bm_dreduce_add(wyy, l1o + 9 * 16);
    __builtin_l1bm_dreduce_add(wzz, l1o + 10 * 16);
    __builtin_l1bm_dreduce_add(wxy, l1o + 11 * 16);
    __builtin_l1bm_dreduce_add(wxz, l1o + 12 * 16);
    __builtin_l1bm_dreduce_add(wyz, l1o + 13 * 16);
    for (int i = 0; i < OUT_CH; i++)
      __builtin_l2bm_gather(l1o + i * 32, l2o + i * 256);
    __builtin_dram_punicast_upload_0(l2o, out + p * PASS_OUT, L2B_OUT);
    __builtin_dram_punicast_upload_1(l2o, out + p * PASS_OUT + L2B_OUT, L2B_OUT);
  }
}
