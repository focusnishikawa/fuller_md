#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025, Takeshi Nishikawa
"""
mncore2/mm_lj_asm_gen.py
MN-Core 2 アセンブリ (VSM) 版: [4] 分子力学 (MMMD) の LJ 分子間力カーネル生成器

  python3 mm_lj_asm_gen.py --natom 60 --npass 2 -o mm_lj_asm_n60_p2.vsm
  assemble3 --loader --output-file mm_lj_asm_n60_p2 mm_lj_asm_n60_p2.vsm
  --fullvir : 非対角ビリアル (Wxy, Wxz, Wyz) も出力 ([5] AIREBO 用, ab_lj_asm_*)
  σ, ε, カットオフは定数ブロック (ホストの fill_consts) で与えるので生成器は共通。

データ配置は mm_layout.hpp (flat=true, extra_lw=32) と同一。
剛体版 (lj_force_asm_gen.py) からの変更点:
  - 力は MAB 縮約せずレーン (= I 側原子) ごとに L1BM へ収集して返す (原子ごとの力)
  - E, Cnt, Wxx, Wyy, Wzz の 5 量だけ MAB 方向に縮約 (非対角ビリアルとトルクは不要)
  - 近傍リスト打ち切りの再現: U = X(レーン) - Y(原子 b), RC2U = relu(U, RC2),
    t = RC2U - r2  (U<0 なら RC2U=-0 で t<0 → ペア除外)
  - L2BM は入力 1 本 + 出力 1 本。パス先頭で入力を L1BM へ移したら直ちに次パスの
    入力 MV を発行して計算と重ねる。
1 原子 b あたり 59 ステップ (--fullvir では 65 ステップ)。
"""
import argparse
import sys

UNITS_PER_PASS = 256
EXTRA_LW = 32
PDM_LW = 512 * 1024
L2BM_LW = 32 * 1024
L1BM_LW = 8 * 1024


def v(addr):
    return f"{addr}v"


# GRF1 ($ls)
LS_B = [[0, 8, 16, 112], [24, 32, 40, 120]]  # x, y, z, Y (偶奇ダブルバッファ)
LS_DX, LS_DY, LS_DZ = 48, 56, 64
LS_T, LS_R, LS_H, LS_M, LS_Y0 = 72, 80, 88, 96, 104
LS_O = [128, 136, 144, 152, 160, 168, 176, 184, 208, 216]  # Fx Fy Fz E Wxx Wyy Wzz Wxy Wxz Wyz
LS_RC2U = 200
# GRF0 ($lr)
LR_X, LR_SR2M, LR_SR6, LR_FM = 0, 8, 16, 24
ACC = dict(SFX=32, SFY=40, SFZ=48, SE=56, SM=64, WXX=72, WYY=80, WZZ=88, WXY=104, WXZ=112, WYZ=120)
LR_U = 96
# LM0 ($lm)
LM_A = [0, 8, 16]
LM_Q25 = 24
LM_XL = 32
# LM1 ($ln)
LN_RC2, LN_ONE, LN_SIG2, LN_NE24, LN_E4, LN_E24 = 0, 8, 16, 24, 32, 40

# mm_layout.hpp の MMConst と一致させる
C_RC2, C_Q25, C_ONE, C_SIG2, C_NE24, C_E4, C_E24, C_ZERO = range(8)


def ls(a):
    return f"$ls{v(a)}"


def lr(a):
    return f"$lr{v(a)}"


def lm(a):
    return f"$lm{v(a)}"


def ln(a):
    return f"$ln{v(a)}"


CONST_DEST = {
    C_RC2: ln(LN_RC2),
    C_Q25: lm(LM_Q25),
    C_ONE: ln(LN_ONE),
    C_SIG2: ln(LN_SIG2),
    C_NE24: ln(LN_NE24),
    C_E4: ln(LN_E4),
    C_E24: ln(LN_E24),
}


class Layout:
    def __init__(self, natom, npass, fullvir=False):
        self.natom = natom
        self.npass = npass
        self.fullvir = fullvir
        self.ns = 8 if fullvir else 5
        NS = self.ns
        self.nb_lw = natom * 16 + EXTRA_LW
        self.nbch = (self.nb_lw + 31) // 32
        self.a_lw = 4 * 2048
        self.b_lw = self.nbch * 256
        self.l2b_in = self.a_lw + self.b_lw
        self.out_l1 = 3 * 256 + NS * 16
        self.out_ch = (self.out_l1 + 31) // 32
        self.l2b_out = self.out_ch * 256
        # L2BM: 入力 1 本 + 出力 1 本
        self.buf = 0
        self.outc = self.l2b_in
        # L1BM
        self.la = 0
        self.lb = 4 * 256
        self.lo = ((self.lb + self.nbch * 32 + 255) // 256) * 256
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


def max_npass(natom, fullvir=False):
    L = Layout(natom, 1, fullvir)
    return PDM_LW // (8 * (L.l2b_in + L.l2b_out))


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
        for l2b in range(8):
            g, c = l2b >> 1, l2b & 1
            self.raw(f"mvp/n{L.l2b_in}i{1 + l2b:02x} $p{L.in_base(p, l2b)}@0 $lc{L.buf}@{g}.{c}")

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

    def pass_head(self, p):
        L = self.L
        self.comment(f"pass {p}: L2BM -> L1BM")
        for k in range(4):
            for i in range(8):
                self.step(f"l2bmd $lc{L.buf + k * 2048 + i * 256} $lb{L.la + k * 256 + i * 32}")
        for i in range(L.nbch):
            self.step(f"l2bmd $lc{L.buf + L.a_lw + i * 256} $lb{L.lb + i * 32}")
        for _ in range(4):
            self.step("nop")
        self.comment("L1BM -> PE : ra, X, constants, zero accumulators, b=0")
        for k in range(3):
            self.step(f"l1bmd $lb{L.la + k * 256} {lm(LM_A[k])}")
        self.step(f"l1bmd $lb{L.la + 3 * 256} {lm(LM_XL)}")
        cbase = L.lb + L.natom * 16
        for c, dst in CONST_DEST.items():
            self.step(f"l1bmp $lb{cbase + c * 4} {dst}")
        zero = cbase + C_ZERO * 4
        for name, a in ACC.items():
            if name in ("WXY", "WXZ", "WYZ") and not L.fullvir:
                continue
            self.step(f"l1bmp $lb{zero} {lr(a)}")
        self.step(f"l1bmp $lb{zero} {ls(LS_M)}")
        for k in range(4):
            self.step(f"l1bmp $lb{L.lb + k * 4} {ls(LS_B[0][k])}")
        self.step("nop")
        self.step("nop")
        self.step("nop")

    def body(self, b):
        """原子 b (J 側) 1 個分。59 ステップ。"""
        L = self.L
        par = b & 1
        B = LS_B[par]
        nxt = b + 1 < L.natom
        Bn = LS_B[par ^ 1]
        D = [LS_DX, LS_DY, LS_DZ]
        s = self.step
        # U = X - Y
        s(f"dvadd {lm(LM_XL)} -{ls(B[3])} {lr(LR_U)}")
        # dd = rb - ra
        for k in range(3):
            s(f"dvadd {ls(B[k])} -{lm(LM_A[k])} {ls(D[k])}")
        # r2 ($mauf 連鎖) ; 並行して RC2U = relu(U, RC2)
        s(f"dvmulu {ls(LS_DX)} {ls(LS_DX)} $nowrite", f"drelu {lr(LR_U)} {ln(LN_RC2)} {ls(LS_RC2U)}")
        s(f"dvfmad {ls(LS_DX)} {ls(LS_DX)} $mauf $nowrite")
        s(f"dvfmau {ls(LS_DY)} {ls(LS_DY)} $mauf $nowrite")
        s(f"dvfmad {ls(LS_DY)} {ls(LS_DY)} $mauf $nowrite")
        s(f"dvfmau {ls(LS_DZ)} {ls(LS_DZ)} $mauf $nowrite")
        s(f"dvfmad {ls(LS_DZ)} {ls(LS_DZ)} $mauf $nowrite")
        # t = RC2U - r2 ; x = max(r2, 0.25)
        s(f"dvadd {ls(LS_RC2U)} -$mauf {ls(LS_T)}", f"dmax $mauf {lm(LM_Q25)} {lr(LR_X)}")
        # y0 = rsqrt(x) ; 前の原子の Cnt を加算
        s(f"dvadd {ls(LS_M)} {lr(ACC['SM'])} {lr(ACC['SM'])}", f"drsqrt $aluf {ls(LS_Y0)}")
        # r0 = y0^2 ; m = relu(t, 1)
        s("dvmulu $aluf $aluf $nowrite", f"drelu {ls(LS_T)} {ln(LN_ONE)} {ls(LS_M)}")
        s(f"dvfmad {ls(LS_Y0)} {ls(LS_Y0)} $mauf {ls(LS_R)}")
        # Newton 4 回
        for _ in range(4):
            s(f"dvfmau -{lr(LR_X)} $mauf {ln(LN_ONE)} $nowrite")
            s(f"dvfmad -{lr(LR_X)} {ls(LS_R)} $mauf $nowrite")
            s(f"dvfmau {ls(LS_R)} $mauf {ls(LS_R)} $nowrite", "lpassa $mauf $nowrite")
            s(f"dvfmad {ls(LS_R)} $aluf $mauf {ls(LS_R)}")
        # sr2 = sig2 * r (マスク)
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
        # 次の原子 (4 成分) を放送 (GRF1 へ書く命令が無いステップに置く)
        pre = [f"l1bmp $lb{L.lb + ((b + 1) * 4 + k) * 4} {ls(Bn[k])}" if nxt else None for k in range(4)]
        # 各成分: f_k = fm' d_k ;  W_kk += d_k f_k ; SF_k += f_k   (5 ステップ)
        for k, (acc_w, acc_f) in enumerate([("WXX", "SFX"), ("WYY", "SFY"), ("WZZ", "SFZ")]):
            d = ls(D[k])
            p0 = pre[0] if k == 0 else (pre[3] if k == 1 else None)
            p1 = pre[1] if k == 0 else None
            p2 = pre[2] if k == 0 else None
            s(f"dvmulu {lr(LR_FM)} {d} $nowrite", p0)
            s(f"dvfmad {lr(LR_FM)} {d} $mauf $nowrite", p1)
            s(f"dvfmau {d} $mauf {lr(ACC[acc_w])} $nowrite", "lpassa $mauf $nowrite", p2)
            s(f"dvfmad {d} $aluf $mauf {lr(ACC[acc_w])}", "lpassa $aluf $nowrite")
            if L.fullvir:  # 非対角: Wxy += dx fy, Wxz += dx fz, Wyz += dy fz
                offd = {1: [(LS_DX, "WXY")], 2: [(LS_DX, "WXZ"), (LS_DY, "WYZ")]}.get(k, [])
                for dsrc, aw in offd:
                    s(f"dvfmau {ls(dsrc)} $aluf {lr(ACC[aw])} $nowrite", "lpassa $aluf $nowrite")
                    s(f"dvfmad {ls(dsrc)} $aluf $mauf {lr(ACC[aw])}", "lpassa $aluf $nowrite")
            s(f"dvadd $aluf {lr(ACC[acc_f])} {lr(ACC[acc_f])}")

    def pass_tail(self, p):
        L = self.L
        s = self.step
        O = LS_O
        self.comment(f"pass {p}: scale, gather F, reduce E/Cnt/W")
        s(f"dvadd {ls(LS_M)} {lr(ACC['SM'])} {lr(ACC['SM'])}")

        def scale(cn, acc, dst):
            s(f"dvmulu {ln(cn)} {lr(acc)} $nowrite")
            s(f"dvfmad {ln(cn)} {lr(acc)} $mauf {ls(dst)}")

        scale(LN_NE24, ACC['SFX'], O[0])
        scale(LN_NE24, ACC['SFY'], O[1])
        scale(LN_NE24, ACC['SFZ'], O[2])
        scale(LN_E4, ACC['SE'], O[3])
        scale(LN_E24, ACC['WXX'], O[4])
        scale(LN_E24, ACC['WYY'], O[5])
        scale(LN_E24, ACC['WZZ'], O[6])
        if L.fullvir:
            scale(LN_E24, ACC['WXY'], O[7])
            scale(LN_E24, ACC['WXZ'], O[8])
            scale(LN_E24, ACC['WYZ'], O[9])
        s("nop")
        s("nop")
        # 前パスの出力 MV 完了を待ってから L1BM/L2BM 出力領域を上書き
        if p > 0:
            self.wait_out()
        for k in range(3):
            s(f"l1bmd {ls(O[k])} $lb{L.lo + k * 256}")
        srcs = [ls(O[3]), lr(ACC['SM']), ls(O[4]), ls(O[5]), ls(O[6])]
        if L.fullvir:
            srcs += [ls(O[7]), ls(O[8]), ls(O[9])]
        for q, src in enumerate(srcs):
            s(f"l1bmr_dfadd {src} $lb{L.lo + 768 + q * 16}")
        s("nop")
        s("nop")
        for i in range(L.out_ch):
            s(f"l2bmd $lb{L.lo + i * 32} $lc{L.outc + i * 256}")
        s("nop")
        s("nop")
        s("nop")
        s("nop")
        self.mv_out(p)

    def gen(self):
        L = self.L
        self.comment(f"MMMD LJ force kernel (MN-Core 2 assembly) natom={L.natom} npass={L.npass}")
        self.mv_in(0)
        for p in range(L.npass):
            self.wait_in()
            self.pass_head(p)
            if p + 1 < L.npass:
                self.mv_in(p + 1)  # 入力バッファは L1BM へ移し終えたので次パスを先読み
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
    ap.add_argument("--fullvir", action="store_true", help="非対角ビリアルも出力 (AIREBO 用)")
    a = ap.parse_args()
    if a.max_npass:
        print(max_npass(a.natom, a.fullvir))
        return
    L = Layout(a.natom, a.npass, a.fullvir)
    L.check()
    txt = Gen(L).gen()
    if a.output == "-":
        sys.stdout.write(txt)
    else:
        with open(a.output, "w") as f:
            f.write(txt)


if __name__ == "__main__":
    main()
