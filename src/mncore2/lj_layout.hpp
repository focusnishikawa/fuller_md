// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2025, Takeshi Nishikawa
/*===========================================================================
  mncore2/lj_layout.hpp
  MN-Core 2 LJ 力カーネルのデータ配置 (MNCL 版・アセンブリ版で共通)

  ■ 計算単位 (unit)
    1 unit = (分子 i, 分子 j, 最小像変位 dm, 原子チャンク c)
    unit 内の 64 レーン (16 MAB x 4 PE) が i 側の原子 a = 64c + lane を担当し、
    j 側の全原子 b (natom 個) を L1BM → PE ブロードキャストで受けて逐次加算する。
  ■ 1 pass = 256 unit = 8 L2B x 8 L1B x 4 cycle
    unit u → l2b = u>>5, l1b = (u>>2)&7, cycle = u&3
  ■ 入力 (DRAM, 4 グループに 1/4 ずつ分割される MNCL バッファ):
    グループ g 部分 = [pass p][L2B c=0,1][A: 3x2048 LW][B: NBCH x 256 LW]
      A: lane 自身の原子座標 ra (k=0,1,2)       L1BM addr m = cycle*64 + lane
      B: dm + rb (j 側原子, k=0,1,2)            L1BM addr m = (b*3+k)*4 + cycle
    L2BM→L1BM 分配 (l2bmd, 256 LW チャンク) により L1BM addr m は
      L2BM addr = (m>>5)*256 + ((m&31)>>3)*64 + l1b*8 + (m&7)
  ■ 出力: 14 量 x (cycle, pe) 部分和 (MAB 方向は l1bmr で縮約済み)
      q = 0..13 : Fx Fy Fz Tx Ty Tz E Cnt Wxx Wyy Wzz Wxy Wxz Wyz
      L1BM addr m = q*16 + cycle*4 + pe → 同じ式で L2BM → DRAM
    F = -Σ fm*dd, T = ra × F, E = Σ m*4ε(sr12-sr6), Cnt = Σ m (カットオフ内対数),
    W = Σ dd ⊗ (fm*dd)  (ホスト側で 0.5 倍・VSHFT 補正)
===========================================================================*/
#pragma once
#include <cstddef>
#include <vector>

namespace mncore2 {

constexpr int UNITS_PER_PASS = 256;
constexpr int LANES = 64;
constexpr int NQ = 14;
constexpr double FAR_COORD = 1.0e5;  // ダミー座標 (必ずカットオフ外)

/* アセンブリ版の定数ブロック (B 領域末尾, L1BM addr = natom*12 + c*4 + cycle)
   l1bmp で全サイクルへ放送するため同じ値を 4 個ずつ置く */
enum LJConst { LJC_RC2P = 0, LJC_Q25, LJC_ONE, LJC_SIG2, LJC_NE24, LJC_E4, LJC_E24, LJC_ZERO, LJC_NUM };

struct LJLayout {
  int natom = 0, npass = 0;
  int extra_lw = 0;   // B 領域末尾の追加語数 (ASM 版の定数ブロック = 32)
  bool flat = false;  // true: PDM 1 本に [pass][L2B 0..7] で連続配置 (ASM 版)
  size_t nb_lw = 0, nbch = 0, a_lw = 0, b_lw = 0, l2b_in = 0, pass_in = 0;
  size_t out_ch = 0, l2b_out = 0, pass_out = 0;
  // pass 内の相対インデックス表 (pass/L2B オフセットを除く)
  std::vector<unsigned> a_off;  // [u][lane][k]  (L2B ブロック内オフセット | l2b<<28)
  std::vector<unsigned> b_off;  // [u][b][k]
  std::vector<unsigned> o_off;  // [u][q][pe]

  LJLayout() = default;
  LJLayout(int na, int np, int extra = 0, bool flat_ = false) { setup(na, np, extra, flat_); }

  static size_t l2bm_of(size_t m, int l1b) {
    size_t i = m >> 5, o = m & 31;
    return i * 256 + (o >> 3) * 64 + (size_t)l1b * 8 + (o & 7);
  }
  void setup(int na, int np, int extra = 0, bool flat_ = false) {
    natom = na;
    npass = np;
    extra_lw = extra;
    flat = flat_;
    nb_lw = (size_t)na * 12 + (size_t)extra;
    nbch = (nb_lw + 31) / 32;
    a_lw = 3 * 2048;
    b_lw = nbch * 256;
    l2b_in = a_lw + b_lw;
    pass_in = 2 * l2b_in;
    out_ch = (NQ * 16 + 31) / 32;
    l2b_out = out_ch * 256;
    pass_out = 2 * l2b_out;
    a_off.assign((size_t)UNITS_PER_PASS * LANES * 3, 0);
    b_off.assign((size_t)UNITS_PER_PASS * na * 3, 0);
    o_off.assign((size_t)UNITS_PER_PASS * NQ * 4, 0);
    for (int u = 0; u < UNITS_PER_PASS; u++) {
      int l2b = u >> 5, l1b = (u >> 2) & 7, cyc = u & 3;
      for (int lane = 0; lane < LANES; lane++)
        for (int k = 0; k < 3; k++)
          a_off[((size_t)u * LANES + lane) * 3 + k] = (unsigned)(k * 2048 + l2bm_of((size_t)cyc * 64 + lane, l1b));
      for (int b = 0; b < na; b++)
        for (int k = 0; k < 3; k++)
          b_off[((size_t)u * na + b) * 3 + k] = (unsigned)(a_lw + l2bm_of((size_t)(b * 3 + k) * 4 + cyc, l1b));
      for (int q = 0; q < NQ; q++)
        for (int pe = 0; pe < 4; pe++)
          o_off[((size_t)u * NQ + q) * 4 + pe] = (unsigned)l2bm_of((size_t)q * 16 + cyc * 4 + pe, l1b);
      (void)l2b;
    }
  }
  size_t in_group_lw() const { return (size_t)npass * pass_in; }
  size_t out_group_lw() const { return (size_t)npass * pass_out; }
  size_t in_total_lw() const { return 4 * in_group_lw(); }
  size_t out_total_lw() const { return 4 * out_group_lw(); }
  // L2B ブロック先頭 (全体バッファ内 LW インデックス)
  size_t in_base(int p, int l2b) const {
    if (flat) return ((size_t)p * 8 + (size_t)l2b) * l2b_in;
    return (size_t)(l2b >> 1) * in_group_lw() + (size_t)p * pass_in + (size_t)(l2b & 1) * l2b_in;
  }
  size_t out_base(int p, int l2b) const {
    if (flat) return ((size_t)p * 8 + (size_t)l2b) * l2b_out;
    return (size_t)(l2b >> 1) * out_group_lw() + (size_t)p * pass_out + (size_t)(l2b & 1) * l2b_out;
  }
  /* 定数ブロック c (LJConst), cycle の L2B ブロック内オフセット */
  size_t const_off(int c, int cyc, int l1b) const {
    return a_lw + l2bm_of((size_t)natom * 12 + (size_t)c * 4 + (size_t)cyc, l1b);
  }
};

}  // namespace mncore2
