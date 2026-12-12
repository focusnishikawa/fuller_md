// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2025, Takeshi Nishikawa
/*===========================================================================
  mncore2/mm_asm_exec.hpp
  [4] MMMD / [5] AIREBO 版 LJ 分子間力カーネル アセンブリ版の実行部
  (libgpfn3 + libgpfn3-loader で実機へ直接投入。投入の共通部は asm_device.hpp)

  カーネル: <kdir>/<prefix>_n<natom>_p<npass>.idma.dat   (mm_lj_asm_gen.py → assemble3 --loader)
            <kdir>/<prefix>_n<natom>_p<npass>.idma.inst.txt ("IDMA <steps>/<q>")
            prefix = mm_lj_asm ([4]) / ab_lj_asm ([5])
  1 回の起動:
    1. 入力 (flat 配置, mm_layout.hpp) を DDMA で PDM(group 0) 先頭へ書く
    2. 命令列を IDMA で投入し完了を待つ
    3. 出力 (PDM の npass*8*l2b_in 以降) を DDMA で読み出す
  通常はパイプライン実行 (MMForceMN::compute がデバイス実行中に前後の起動の
  unpack/pack を行う)。環境変数 MNCORE2_MM_ASM_DUMP=<prefix> を指定すると
  同期実行に戻し、各起動の入出力を <prefix>_p<np>.{in,out}.bin に保存する。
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
#include "mm_backend.hpp"

namespace mncore2 {

class MMExecASM : public MMExecutor {
 public:
  MMExecASM(int natom, const std::string& kdir, const MMParams& prm = MMParams())
      : natom_(natom), kdir_(kdir), prm_(prm) {
    dump_ = getenv("MNCORE2_MM_ASM_DUMP");
    for (int np = 1; np <= 8; np++)
      if (mm_file_exists(path(np) + ".idma.dat") && mm_file_exists(path(np) + ".idma.inst.txt")) avail_.push_back(np);
  }
  std::string name() const override { return "assembly kernel on mncore2:" + dev_.devname(); }
  std::vector<int> variants() const override { return avail_; }
  int extra_lw() const override { return 32; }
  bool flat() const override { return true; }
  int ns() const override { return prm_.ns; }
  void fill_consts(const MMLayout& L, double* in) const override {
    const double sigma = prm_.sigma, eps = prm_.eps, rcut = 3.0 * sigma;
    double c[MMC_NUM];
    c[MMC_RC2] = rcut * rcut;  // relu(c - r2): r2 <= rc^2 と同値 (元コードは r2>RCUT2 を除外)
    c[MMC_Q25] = 0.25;
    c[MMC_ONE] = 1.0;
    c[MMC_SIG2] = sigma * sigma;
    c[MMC_NE24] = -24.0 * eps;
    c[MMC_E4] = 4.0 * eps;
    c[MMC_E24] = 24.0 * eps;
    c[MMC_ZERO] = 0.0;
    for (int p = 0; p < L.npass; p++)
      for (int l2b = 0; l2b < 8; l2b++)
        for (int l1b = 0; l1b < 8; l1b++)
          for (int k = 0; k < MMC_NUM; k++)
            for (int cyc = 0; cyc < 4; cyc++) in[L.in_base(p, l2b) + L.const_off(k, cyc, l1b)] = c[k];
  }
  /* 同期実行 (ダンプ時) */
  void run(int np, const MMLayout& L, const double* in, double* out) override {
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
  void p_put(int, const MMLayout& L, const double* in) override { dev_.put(in, L.in_total_lw()); }
  void p_exec(int np) override { dev_.exec(dev_.kernel(path(np))); }
  void p_wait() override { dev_.wait(); }
  void p_get(int np, const MMLayout& L, int buf) override {
    dev_.get((uint64_t)np * 8 * L.l2b_in, L.out_total_lw(), buf);
  }
  void p_finish() override { dev_.finish(); }
  const uint64_t* p_raw(int buf) const override { return dev_.raw(buf); }

 private:
  int natom_;
  std::string kdir_;
  MMParams prm_;
  AsmDevice dev_;
  const char* dump_ = nullptr;
  std::vector<int> avail_;

  std::string path(int np) const {
    return kdir_ + "/" + prm_.asm_prefix + "_n" + std::to_string(natom_) + "_p" + std::to_string(np);
  }
};

}  // namespace mncore2
