#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025, Takeshi Nishikawa
"""
mncore2/lj_force_asm_gen.py
MN-Core 2 アセンブリ (VSM) 版 LJ 剛体分子間力カーネルの生成器

  python3 lj_force_asm_gen.py --natom 60 --npass 4 -o lj_force_n60_p4.vsm
  assemble3 --loader --output-file lj_force_n60_p4 lj_force_n60_p4.vsm

データ配置は lj_layout.hpp (flat=true, extra_lw=32) と同一。
  PDM (group 0, 512Ki LW) : 入力 [pass][L2B 0..7][A | B] , 出力 [pass][L2B 0..7][14 量]
  ホストは DDMA で PDM に入力を置き、本カーネルが MV で 8 個の L2BM へ配る。
  次パスの入力 MV は現パスの計算と重ねて先読みする (L2BM ダブルバッファ)。

1 原子 b あたりの PE 命令列 (64 ステップ, MAU は 63 ステップ稼働)
  dd = rb - ra, r2 = |dd|^2,  t = prev(rc^2) - r2  (t>=0 ⇔ r2<rc^2)
  x = max(r2, 0.25), r = rsqrt(x)^2 → Newton 4 回 (e=1-xr, r+=re) で 1/x
  sr2 = relu(t, sig2*r) (カットオフ外は 0), sr6, sr12
  fm' = (2 sr12 - sr6) r,  F' += fm' dd,  W' += dd ⊗ fm' dd,  E' += sr12 - sr6,  Cnt += relu(t, 1)
  パス終了時に F = -24eps F', E = 4eps E', W = 24eps W', T = ra × F を求め MAB 方向に縮約。

レジスタ割付 (ワードアドレス, 1 ベクトル = 4 サイクル x 1 長語 = 8 語)
  1 ステップ内で同じ PE メモリから読めるアドレスは 1 種類なので、
  オペランドを GRF0/GRF1/LM0/LM1 と演算結果フォワーディング ($mauf/$aluf) に振り分けている。
"""
import argparse
import sys

# ---- 物理定数 (元コードと同じ式) ----
sigma_LJ = 3.431
eps_LJ = 2.635e-3
RCUT = 3.0 * sigma_LJ

UNITS_PER_PASS = 256
NQ = 14
EXTRA_LW = 32
PDM_LW = 512 * 1024
L2BM_LW = 32 * 1024
L1BM_LW = 8 * 1024


def v(addr):
    return f"{addr}v"


# GRF1 ($ls)
LS_B = [[0, 8, 16], [24, 32, 40]]
LS_DX, LS_DY, LS_DZ = 48, 56, 64
LS_T, LS_R, LS_H, LS_M, LS_Y0 = 72, 80, 88, 96, 104
LS_OUT = 128  # 出力 14 ベクトル (128..239)
# GRF0 ($lr)
LR_X, LR_SR2M, LR_SR6, LR_FM = 0, 8, 16, 24
ACC = dict(SFX=32, SFY=40, SFZ=48, SE=56, SM=64, WXX=72, WYY=80, WZZ=88, WXY=96, WXZ=104, WYZ=112)
# LM0 ($lm)
LM_A = [0, 8, 16]
LM_Q25 = 24
# LM1 ($ln)
LN_RC2, LN_ONE, LN_SIG2, LN_NE24, LN_E4, LN_E24 = 0, 8, 16, 24, 32, 40

# 定数ブロックの順序 (lj_layout.hpp の LJConst と一致させる)
C_RC2P, C_Q25, C_ONE, C_SIG2, C_NE24, C_E4, C_E24, C_ZERO = range(8)
CONST_DEST = {
    C_RC2P: f"$ln{v(LN_RC2)}",
    C_Q25: f"$lm{v(LM_Q25)}",
    C_ONE: f"$ln{v(LN_ONE)}",
    C_SIG2: f"$ln{v(LN_SIG2)}",
    C_NE24: f"$ln{v(LN_NE24)}",
    C_E4: f"$ln{v(LN_E4)}",
    C_E24: f"$ln{v(LN_E24)}",
}


def ls(a):
    return f"$ls{v(a)}"


def lr(a):
    return f"$lr{v(a)}"


def lm(a):
    return f"$lm{v(a)}"


def ln(a):
    return f"$ln{v(a)}"


class Layout:
    def __init__(self, natom, npass):
        self.natom = natom
        self.npass = npass
        self.nb_lw = natom * 12 + EXTRA_LW
        self.nbch = (self.nb_lw + 31) // 32
        self.a_lw = 3 * 2048
        self.b_lw = self.nbch * 256
        self.l2b_in = self.a_lw + self.b_lw
        self.out_ch = (NQ * 16 + 31) // 32
        self.l2b_out = self.out_ch * 256
        # L2BM: 入力ダブルバッファ + 出力
        self.buf = [0, self.l2b_in]
        self.outc = 2 * self.l2b_in
        # L1BM
        self.la = 0
        self.lb = 3 * 256
        self.lo = self.lb + self.nbch * 32
        # PDM
        self.outp = npass * 8 * self.l2b_in

    def in_base(self, p, l2b):
        return (p * 8 + l2b) * self.l2b_in

    def out_base(self, p, l2b):
        return self.outp + (p * 8 + l2b) * self.l2b_out

    def check(self):
        if self.outc + self.l2b_out > L2BM_LW:
            raise SystemExit(f"L2BM overflow: natom={self.natom}")
        if self.lo + self.out_ch * 32 > L1BM_LW:
            raise SystemExit(f"L1BM overflow: natom={self.natom}")
        if self.outp + self.npass * 8 * self.l2b_out > PDM_LW:
            raise SystemExit(f"PDM overflow: natom={self.natom} npass={self.npass}")


def max_npass(natom):
    L = Layout(natom, 1)
    per = 8 * (L.l2b_in + L.l2b_out)
    return PDM_LW // per


class Gen:
    def __init__(self, L):
        self.L = L
        self.lines = []

    def step(self, *ins):
        ins = [s for s in ins if s]
        self.lines.append("; ".join(ins) if ins else "nop")

    def raw(self, s):
        self.lines.append(s)

    def comment(self, s):
        self.lines.append(f"# {s}")

    # ---- MV ----
    def mv_in(self, p):
        L = self.L
        buf = L.buf[p & 1]
        for l2b in range(8):
            g, c = l2b >> 1, l2b & 1
            self.raw(f"mvp/n{L.l2b_in}i{1 + l2b:02x} $p{L.in_base(p, l2b)}@0 $lc{buf}@{g}.{c}")

    def wait_in(self):
        for l2b in range(8):
            self.step("nop", f"wait i{1 + l2b:02x}")

    def mv_out(self, p):
        L = self.L
        for l2b in range(8):
            g, c = l2b >> 1, l2b & 1
            self.raw(f"mvp/n{L.l2b_out}i{9 + l2b:02x} $lc{L.outc}@{g}.{c} $p{L.out_base(p, l2b)}@0")

    def wait_out(self):
        for l2b in range(8):
            self.step("nop", f"wait i{9 + l2b:02x}")

    # ---- 1 パス分 ----
    def pass_head(self, p):
        L = self.L
        buf = L.buf[p & 1]
        self.comment(f"pass {p}: L2BM -> L1BM")
        for k in range(3):
            for i in range(8):
                self.step(f"l2bmd $lc{buf + k * 2048 + i * 256} $lb{L.la + k * 256 + i * 32}")
        for i in range(L.nbch):
            self.step(f"l2bmd $lc{buf + L.a_lw + i * 256} $lb{L.lb + i * 32}")
        self.step("nop")
        self.step("nop")
        self.comment("L1BM -> PE : ra, constants, zero accumulators, b=0")
        for k in range(3):
            self.step(f"l1bmd $lb{L.la + k * 256} {lm(LM_A[k])}")
        cbase = L.lb + L.natom * 12
        for c, dst in CONST_DEST.items():
            self.step(f"l1bmp $lb{cbase + c * 4} {dst}")
        zero = cbase + C_ZERO * 4
        for a in ACC.values():
            self.step(f"l1bmp $lb{zero} {lr(a)}")
        self.step(f"l1bmp $lb{zero} {ls(LS_M)}")
        for k in range(3):
            self.step(f"l1bmp $lb{L.lb + k * 4} {ls(LS_B[0][k])}")
        self.step("nop")
        self.step("nop")
        self.step("nop")

    def body(self, b):
        """原子 b (j 側) 1 個分。64 ステップ。"""
        L = self.L
        par = b & 1
        B = LS_B[par]
        nxt = b + 1 < L.natom
        Bn = LS_B[par ^ 1]
        D = [LS_DX, LS_DY, LS_DZ]
        s = self.step
        # dd = rb - ra
        for k in range(3):
            s(f"dvadd {ls(B[k])} -{lm(LM_A[k])} {ls(D[k])}")
        # r2 = dx^2 + dy^2 + dz^2  ($mauf 連鎖)
        s(f"dvmulu {ls(LS_DX)} {ls(LS_DX)} $nowrite")
        s(f"dvfmad {ls(LS_DX)} {ls(LS_DX)} $mauf $nowrite")
        s(f"dvfmau {ls(LS_DY)} {ls(LS_DY)} $mauf $nowrite")
        s(f"dvfmad {ls(LS_DY)} {ls(LS_DY)} $mauf $nowrite")
        s(f"dvfmau {ls(LS_DZ)} {ls(LS_DZ)} $mauf $nowrite")
        s(f"dvfmad {ls(LS_DZ)} {ls(LS_DZ)} $mauf $nowrite")
        # t = rc2' - r2 ; x = max(r2, 0.25)
        s(f"dvadd {ln(LN_RC2)} -$mauf {ls(LS_T)}", f"dmax $mauf {lm(LM_Q25)} {lr(LR_X)}")
        # y0 = rsqrt(x) ; 前の原子の Cnt を加算
        s(f"dvadd {ls(LS_M)} {lr(ACC['SM'])} {lr(ACC['SM'])}", f"drsqrt $aluf {ls(LS_Y0)}")
        # r0 = y0^2 ; m = relu(t, 1)
        s("dvmulu $aluf $aluf $nowrite", f"drelu {ls(LS_T)} {ln(LN_ONE)} {ls(LS_M)}")
        s(f"dvfmad {ls(LS_Y0)} {ls(LS_Y0)} $mauf {ls(LS_R)}")
        # Newton 4 回: e = 1 - x r ; r = r + r e
        for _ in range(4):
            s(f"dvfmau -{lr(LR_X)} $mauf {ln(LN_ONE)} $nowrite")
            s(f"dvfmad -{lr(LR_X)} {ls(LS_R)} $mauf $nowrite")
            s(f"dvfmau {ls(LS_R)} $mauf {ls(LS_R)} $nowrite", "lpassa $mauf $nowrite")
            s(f"dvfmad {ls(LS_R)} $aluf $mauf {ls(LS_R)}")
        # sr2 = sig2 * r, カットオフでマスク
        s(f"dvmulu {ln(LN_SIG2)} $mauf $nowrite")
        s(f"dvfmad {ln(LN_SIG2)} {ls(LS_R)} $mauf $nowrite")
        s(f"drelu {ls(LS_T)} $mauf {lr(LR_SR2M)}")
        # sr4, sr6, sr12
        s("dvmulu $aluf $aluf $nowrite")
        s(f"dvfmad {lr(LR_SR2M)} {lr(LR_SR2M)} $mauf $nowrite")
        s(f"dvmulu $mauf {lr(LR_SR2M)} $nowrite", "lpassa $mauf $nowrite")
        s(f"dvfmad $aluf {lr(LR_SR2M)} $mauf {lr(LR_SR6)}")
        s("dvmulu $mauf $mauf $nowrite", "lpassa $mauf $nowrite")
        s("dvfmad $aluf $aluf $mauf $nowrite")
        # h = sr12 - sr6 ; g = h + sr12 ; fm' = g r
        s(f"dvadd $mauf -{lr(LR_SR6)} {ls(LS_H)}", "lpassa $mauf $nowrite")
        s("dvadd $mauf $aluf $nowrite")
        s(f"dvmulu $mauf {ls(LS_R)} $nowrite", "lpassa $mauf $nowrite")
        s(f"dvfmad $aluf {ls(LS_R)} $mauf {lr(LR_FM)}")
        s(f"dvadd {ls(LS_H)} {lr(ACC['SE'])} {lr(ACC['SE'])}")
        # 次の原子の座標を放送 (GRF1 へ書く命令が無いステップに置く)
        pre = [f"l1bmp $lb{L.lb + ((b + 1) * 3 + k) * 4} {ls(Bn[k])}" if nxt else None for k in range(3)]
        # fx と W の x 行
        s(f"dvmulu {lr(LR_FM)} {ls(LS_DX)} $nowrite", pre[0])
        s(f"dvfmad {lr(LR_FM)} {ls(LS_DX)} $mauf $nowrite", pre[1])
        s(f"dvfmau {ls(LS_DX)} $mauf {lr(ACC['WXX'])} $nowrite", "lpassa $mauf $nowrite", pre[2])
        s(f"dvfmad {ls(LS_DX)} $aluf $mauf {lr(ACC['WXX'])}", "lpassa $aluf $nowrite")
        s(f"dvadd $aluf {lr(ACC['SFX'])} {lr(ACC['SFX'])}")
        # fy
        s(f"dvmulu {lr(LR_FM)} {ls(LS_DY)} $nowrite")
        s(f"dvfmad {lr(LR_FM)} {ls(LS_DY)} $mauf $nowrite")
        s(f"dvfmau {ls(LS_DY)} $mauf {lr(ACC['WYY'])} $nowrite", "lpassa $mauf $nowrite")
        s(f"dvfmad {ls(LS_DY)} $aluf $mauf {lr(ACC['WYY'])}", "lpassa $aluf $nowrite")
        s(f"dvfmau {ls(LS_DX)} $aluf {lr(ACC['WXY'])} $nowrite", "lpassa $aluf $nowrite")
        s(f"dvfmad {ls(LS_DX)} $aluf $mauf {lr(ACC['WXY'])}", "lpassa $aluf $nowrite")
        s(f"dvadd $aluf {lr(ACC['SFY'])} {lr(ACC['SFY'])}")
        # fz
        s(f"dvmulu {lr(LR_FM)} {ls(LS_DZ)} $nowrite")
        s(f"dvfmad {lr(LR_FM)} {ls(LS_DZ)} $mauf $nowrite")
        s(f"dvfmau {ls(LS_DZ)} $mauf {lr(ACC['WZZ'])} $nowrite", "lpassa $mauf $nowrite")
        s(f"dvfmad {ls(LS_DZ)} $aluf $mauf {lr(ACC['WZZ'])}", "lpassa $aluf $nowrite")
        s(f"dvfmau {ls(LS_DX)} $aluf {lr(ACC['WXZ'])} $nowrite", "lpassa $aluf $nowrite")
        s(f"dvfmad {ls(LS_DX)} $aluf $mauf {lr(ACC['WXZ'])}", "lpassa $aluf $nowrite")
        s(f"dvfmau {ls(LS_DY)} $aluf {lr(ACC['WYZ'])} $nowrite", "lpassa $aluf $nowrite")
        s(f"dvfmad {ls(LS_DY)} $aluf $mauf {lr(ACC['WYZ'])}", "lpassa $aluf $nowrite")
        s(f"dvadd $aluf {lr(ACC['SFZ'])} {lr(ACC['SFZ'])}")

    def pass_tail(self, p):
        L = self.L
        s = self.step
        O = [LS_OUT + q * 8 for q in range(NQ)]
        self.comment(f"pass {p}: scale, torque, reduce")
        s(f"dvadd {ls(LS_M)} {lr(ACC['SM'])} {lr(ACC['SM'])}")

        def scale(cn, acc, dst):
            s(f"dvmulu {ln(cn)} {lr(acc)} $nowrite")
            s(f"dvfmad {ln(cn)} {lr(acc)} $mauf {ls(dst)}")

        scale(LN_NE24, ACC['SFX'], O[0])
        scale(LN_NE24, ACC['SFY'], O[1])
        scale(LN_NE24, ACC['SFZ'], O[2])
        scale(LN_E4, ACC['SE'], O[6])
        scale(LN_E24, ACC['WXX'], O[8])
        scale(LN_E24, ACC['WYY'], O[9])
        scale(LN_E24, ACC['WZZ'], O[10])
        scale(LN_E24, ACC['WXY'], O[11])
        scale(LN_E24, ACC['WXZ'], O[12])
        scale(LN_E24, ACC['WYZ'], O[13])

        def cross(a1, f1, a2, f2, dst):  # dst = a1*f1 - a2*f2
            s(f"dvmulu {lm(LM_A[a1])} {ls(O[f1])} $nowrite")
            s(f"dvfmad {lm(LM_A[a1])} {ls(O[f1])} $mauf $nowrite")
            s(f"dvfmau -{lm(LM_A[a2])} {ls(O[f2])} $mauf $nowrite")
            s(f"dvfmad -{lm(LM_A[a2])} {ls(O[f2])} $mauf {ls(dst)}")

        cross(1, 2, 2, 1, O[3])  # Tx = ay Fz - az Fy
        cross(2, 0, 0, 2, O[4])  # Ty = az Fx - ax Fz
        cross(0, 1, 1, 0, O[5])  # Tz = ax Fy - ay Fx
        s("nop")
        s("nop")
        for q in range(NQ):
            src = lr(ACC['SM']) if q == 7 else ls(O[q])
            s(f"l1bmr_dfadd {src} $lb{L.lo + q * 16}")
        s("nop")
        s("nop")
        if p > 0:
            self.wait_out()
        for i in range(L.out_ch):
            s(f"l2bmd $lb{L.lo + i * 32} $lc{L.outc + i * 256}")
        s("nop")
        s("nop")
        s("nop")
        s("nop")
        self.mv_out(p)

    def gen(self):
        L = self.L
        self.comment(f"LJ force kernel (MN-Core 2 assembly) natom={L.natom} npass={L.npass}")
        self.mv_in(0)
        for p in range(L.npass):
            self.wait_in()
            if p + 1 < L.npass:
                self.mv_in(p + 1)
            self.pass_head(p)
            self.comment(f"pass {p}: pair loop")
            for b in range(L.natom):
                self.body(b)
            self.pass_tail(p)
        self.wait_out()
        return "\n".join(self.lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--natom", type=int, required=True)
    ap.add_argument("--npass", type=int, default=1)
    ap.add_argument("-o", "--output", default="-")
    ap.add_argument("--max-npass", action="store_true", help="PDM に収まる最大パス数を表示")
    a = ap.parse_args()
    if a.max_npass:
        print(max_npass(a.natom))
        return
    L = Layout(a.natom, a.npass)
    L.check()
    txt = Gen(L).gen()
    if a.output == "-":
        sys.stdout.write(txt)
    else:
        with open(a.output, "w") as f:
            f.write(txt)


if __name__ == "__main__":
    main()
