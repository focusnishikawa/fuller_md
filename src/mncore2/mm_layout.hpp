// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2025, Takeshi Nishikawa
/*===========================================================================
  mncore2/mm_layout.hpp
  MN-Core 2 分子力学 (MMMD) 版 LJ 分子間力カーネルのデータ配置
  (MNCL 版 mm_lj_kernel.c・アセンブリ版 mm_lj_asm_gen.py で共通)

  [4] fuller_LJ_npt_mmmd は全原子フレキシブルモデルなので、剛体版
  (lj_layout.hpp) と違い「原子ごとの力」を返す必要がある。

  ■ 計算単位 (unit)
    1 unit = (分子 I, 分子 J, 原子チャンク c, 最小像変位 dm)   I != J
    64 レーンが I 側原子 a = 64c + lane を担当し、J 側の全原子 b を
    L1BM ブロードキャストで受けて逐次加算する。力は I 側原子にのみ加える
    (J→I の unit も別途作るので作用反作用はホスト側で両方向の unit として扱う)。
  ■ 近傍リストの打ち切り再現
    元コードの LJ 近傍リストは原子単位の half list (j>i) で、1 原子あたり
    MAX_LJ_NEIGH 個で打ち切る (昇順に詰めるので「last(i) 以下の j のみ」と同値)。
    ペア (a,b) の採否を「レーン値 X - j 原子値 Y >= 0」で表す:
      I<J : X = last(a) - J先頭,  Y = b (J 内番号)         → b(全体) <= last(a)
      I>J : X = -a (I 内番号),    Y = -(last(b) - I先頭)   → a(全体) <= last(b)
    打ち切りの無い原子は last = +LAST_INF。
  ■ 1 pass = 256 unit = 8 L2B x 8 L1B x 4 cycle
    unit u → l2b = u>>5, l1b = (u>>2)&7, cycle = u&3
  ■ 入力 1 L2B ブロック = [A: 4 x 2048 LW][B: NBCH x 256 LW]
      A: レーン原子 (x, y, z, X)      L1BM addr m = k*256 + cycle*64 + lane
      B: J 側原子 (dm+rb の x,y,z, Y)  L1BM addr m = (b*4+k)*4 + cycle
         (アセンブリ版は B 末尾に定数ブロック 32 語: addr = natom*16 + c*4 + cycle)
    L2BM→L1BM 分配 (l2bmd, 256 LW チャンク) により
      L2BM addr = (m>>5)*256 + ((m&31)>>3)*64 + l1b*8 + (m&7)
  ■ 出力 1 L2B ブロック (L1BM で組み立てて同じ式で L2BM へ)
      F : レーンごとの力 Fx,Fy,Fz        L1BM addr m = k*256 + cycle*64 + lane
      S : NS 量 x (cycle, pe) の部分和    L1BM addr m = 768 + q*16 + cycle*4 + pe
          q = 0..4 : E (Σ4ε(sr12-sr6)), Cnt (ペア数), Wxx, Wyy, Wzz
          q = 5..7 : Wxy, Wxz, Wyz  (NS=8: 全ビリアル版。[5] AIREBO の LJ で使用)
  ■ LJ パラメータ (σ, ε, カットオフ) はカーネルの定数で与える:
      [4] MMMD   : σ=3.431, ε=2.635e-3, NS=5   (カーネル名 mm_lj_*)
      [5] AIREBO : σ=3.40,  ε=2.84e-3,  NS=8   (カーネル名 ab_lj_*)
===========================================================================*/
#pragma once
#include <cstddef>
#include <vector>

namespace mncore2 {

constexpr int MM_UNITS_PER_PASS = 256;
constexpr int MM_LANES = 64;
constexpr int MM_NA = 4;  // A 成分数 (x, y, z, X)
constexpr int MM_NB = 4;  // B 成分数 (x, y, z, Y)
constexpr int MM_NS_MAX = 8;  // 部分和の量数 (最大)
constexpr double MM_FAR = 1.0e5;       // ダミー座標 (必ずカットオフ外)
constexpr double MM_LAST_INF = 1.0e9;  // 打ち切り無し

/* アセンブリ版の定数ブロック */
enum MMConst { MMC_RC2 = 0, MMC_Q25, MMC_ONE, MMC_SIG2, MMC_NE24, MMC_E4, MMC_E24, MMC_ZERO, MMC_NUM };

struct MMLayout {
  int natom = 0, npass = 0;
  int extra_lw = 0;
  int ns = 5;         // 部分和の量数 (5 または 8)
  bool flat = false;  // true: [pass][L2B 0..7] 連続配置 (アセンブリ版, PDM)
  size_t nb_lw = 0, nbch = 0, a_lw = 0, b_lw = 0, l2b_in = 0, pass_in = 0;
  size_t out_l1 = 0, out_ch = 0, l2b_out = 0, pass_out = 0;
  std::vector<unsigned> a_off;  // [u][lane][k<4]
  std::vector<unsigned> b_off;  // [u][b][k<4]
  std::vector<unsigned> f_off;  // [u][lane][k<3]
  std::vector<unsigned> s_off;  // [u][q<ns][pe<4]

  static size_t l2bm_of(size_t m, int l1b) {
    size_t i = m >> 5, o = m & 31;
    return i * 256 + (o >> 3) * 64 + (size_t)l1b * 8 + (o & 7);
  }
  void setup(int na, int np, int extra = 0, bool flat_ = false, int ns_ = 5) {
    natom = na;
    ns = ns_;
    npass = np;
    extra_lw = extra;
    flat = flat_;
    nb_lw = (size_t)na * MM_NB * 4 + (size_t)extra;
    nbch = (nb_lw + 31) / 32;
    a_lw = (size_t)MM_NA * 2048;
    b_lw = nbch * 256;
    l2b_in = a_lw + b_lw;
    pass_in = 2 * l2b_in;
    out_l1 = 3 * 256 + (size_t)ns * 16;
    out_ch = (out_l1 + 31) / 32;
    l2b_out = out_ch * 256;
    pass_out = 2 * l2b_out;
    a_off.assign((size_t)MM_UNITS_PER_PASS * MM_LANES * MM_NA, 0);
    b_off.assign((size_t)MM_UNITS_PER_PASS * na * MM_NB, 0);
    f_off.assign((size_t)MM_UNITS_PER_PASS * MM_LANES * 3, 0);
    s_off.assign((size_t)MM_UNITS_PER_PASS * ns * 4, 0);
    for (int u = 0; u < MM_UNITS_PER_PASS; u++) {
      int l1b = (u >> 2) & 7, cyc = u & 3;
      for (int lane = 0; lane < MM_LANES; lane++) {
        for (int k = 0; k < MM_NA; k++)
          a_off[((size_t)u * MM_LANES + lane) * MM_NA + k] =
              (unsigned)(k * 2048 + l2bm_of((size_t)cyc * 64 + lane, l1b));
        for (int k = 0; k < 3; k++)
          f_off[((size_t)u * MM_LANES + lane) * 3 + k] = (unsigned)l2bm_of((size_t)k * 256 + cyc * 64 + lane, l1b);
      }
      for (int b = 0; b < na; b++)
        for (int k = 0; k < MM_NB; k++)
          b_off[((size_t)u * na + b) * MM_NB + k] =
              (unsigned)(a_lw + l2bm_of((size_t)(b * MM_NB + k) * 4 + cyc, l1b));
      for (int q = 0; q < ns; q++)
        for (int pe = 0; pe < 4; pe++)
          s_off[((size_t)u * ns + q) * 4 + pe] = (unsigned)l2bm_of(768 + (size_t)q * 16 + cyc * 4 + pe, l1b);
    }
  }
  size_t in_group_lw() const { return (size_t)npass * pass_in; }
  size_t out_group_lw() const { return (size_t)npass * pass_out; }
  size_t in_total_lw() const { return 4 * in_group_lw(); }
  size_t out_total_lw() const { return 4 * out_group_lw(); }
  size_t in_base(int p, int l2b) const {
    if (flat) return ((size_t)p * 8 + (size_t)l2b) * l2b_in;
    return (size_t)(l2b >> 1) * in_group_lw() + (size_t)p * pass_in + (size_t)(l2b & 1) * l2b_in;
  }
  size_t out_base(int p, int l2b) const {
    if (flat) return ((size_t)p * 8 + (size_t)l2b) * l2b_out;
    return (size_t)(l2b >> 1) * out_group_lw() + (size_t)p * pass_out + (size_t)(l2b & 1) * l2b_out;
  }
  size_t const_off(int c, int cyc, int l1b) const {
    return a_lw + l2bm_of((size_t)natom * MM_NB * 4 + (size_t)c * 4 + (size_t)cyc, l1b);
  }
};

}  // namespace mncore2
