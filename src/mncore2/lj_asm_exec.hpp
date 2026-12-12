// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2025, Takeshi Nishikawa
/*===========================================================================
  mncore2/lj_asm_exec.hpp
  LJ 力カーネル アセンブリ版の実行部 (libgpfn3 + libgpfn3-loader で実機へ直接投入)

  カーネル: <kdir>/lj_force_asm_n<natom>_p<npass>.idma.dat   (assemble3 --loader 出力)
            <kdir>/lj_force_asm_n<natom>_p<npass>.idma.inst.txt ("IDMA <steps>/<q>")
  1 回の起動:
    1. 入力 (flat 配置, lj_layout.hpp) を DDMA で PDM(group 0) 先頭へ書く
    2. 命令列を IDMA で投入し完了 (命令カウンタ) を待つ
    3. 出力 (PDM の npass*8*l2b_in 以降) を DDMA で読み出す
  通常はパイプライン実行 (LJForceMN::compute がデバイス実行中に前後の起動の
  unpack/pack を行う。投入の共通部と順序制約は asm_device.hpp)。環境変数
  MNCORE2_ASM_DUMP=<prefix> を指定すると同期実行に戻し、入出力を保存する。
  ビルド: ホストの g++ で  -Isrc/mncore2/compat  -lgpfn3-loader -lgpfn3 -lnuma -lpthread
  デバイス名は環境変数 MNCORE2_DEVICE (既定 mnc2p1s0)。
===========================================================================*/
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "asm_device.hpp"
#include "lj_backend.hpp"

namespace mncore2 {

class LJExecASM : public LJExecutor {
 public:
  LJExecASM(int natom, const std::string& kdir) : natom_(natom), kdir_(kdir) {
    dump_ = getenv("MNCORE2_ASM_DUMP");
    for (int np = 1; np <= 8; np++)
      if (file_exists(path(np) + ".idma.dat") && file_exists(path(np) + ".idma.inst.txt")) avail_.push_back(np);
  }
  std::string name() const override { return "assembly kernel on mncore2:" + dev_.devname(); }
  std::vector<int> variants() const override { return avail_; }
  int extra_lw() const override { return 32; }
  bool flat() const override { return true; }
  void fill_consts(const LJLayout& L, double* in) const override {
    const double sigma = 3.431, eps = 2.635e-3, rcut = 3.0 * sigma;
    double c[LJC_NUM];
    c[LJC_RC2P] = std::nextafter(rcut * rcut, 0.0);  // relu(c - r2): r2 < rc^2 と同値
    c[LJC_Q25] = 0.25;
    c[LJC_ONE] = 1.0;
    c[LJC_SIG2] = sigma * sigma;
    c[LJC_NE24] = -24.0 * eps;
    c[LJC_E4] = 4.0 * eps;
    c[LJC_E24] = 24.0 * eps;
    c[LJC_ZERO] = 0.0;
    for (int p = 0; p < L.npass; p++)
      for (int l2b = 0; l2b < 8; l2b++)
        for (int l1b = 0; l1b < 8; l1b++)
          for (int k = 0; k < LJC_NUM; k++)
            for (int cyc = 0; cyc < 4; cyc++) in[L.in_base(p, l2b) + L.const_off(k, cyc, l1b)] = c[k];
  }
  /* 同期実行 (ダンプ時) */
  void run(int np, const LJLayout& L, const double* in, double* out) override {
    const size_t nin = L.in_total_lw(), nout = L.out_total_lw();
    const uint64_t out_addr = (uint64_t)np * 8 * L.l2b_in;  // PDM 長語アドレス
    dev_.run_sync(dev_.kernel(path(np)), in, nin, out, out_addr, nout);
    if (dump_) {
      std::string pre = std::string(dump_) + "_p" + std::to_string(np);
      if (FILE* f = fopen((pre + ".in.bin").c_str(), "wb")) { fwrite(in, 8, nin, f); fclose(f); }
      if (FILE* f = fopen((pre + ".out.bin").c_str(), "wb")) { fwrite(out, 8, nout, f); fclose(f); }
    }
  }
  /* パイプライン実行 (asm_device.hpp 参照) */
  bool pipelined() const override { return dump_ == nullptr; }
  void p_put(int, const LJLayout& L, const double* in) override { dev_.put(in, L.in_total_lw()); }
  void p_exec(int np) override { dev_.exec(dev_.kernel(path(np))); }
  void p_wait() override { dev_.wait(); }
  void p_get(int np, const LJLayout& L, int buf) override {
    dev_.get((uint64_t)np * 8 * L.l2b_in, L.out_total_lw(), buf);
  }
  void p_finish() override { dev_.finish(); }
  const uint64_t* p_raw(int buf) const override { return dev_.raw(buf); }

 private:
  int natom_;
  std::string kdir_;
  AsmDevice dev_;
  const char* dump_ = nullptr;
  std::vector<int> avail_;

  std::string path(int np) const {
    return kdir_ + "/lj_force_asm_n" + std::to_string(natom_) + "_p" + std::to_string(np);
  }
};

}  // namespace mncore2
