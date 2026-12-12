// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2025, Takeshi Nishikawa
/*===========================================================================
  mncore2/lj_backend.hpp
  LJ 剛体分子間力の MN-Core 2 オフロード (ホスト側)

  ホストが分子ペア単位の作業 (unit) を作り、データを lj_layout.hpp の配置に
  パックしてデバイスへ送り、14 量の部分和を受け取って分子ごとに集約する。
  デバイス実行部 (Executor) は 2 種類:
    - MNCL 版  : mnclc でコンパイルした C カーネル (lj_force_kernel.c)
    - ASM 版   : 手書きアセンブリ (VSM) を assemble3 で命令列化し、
                 libgpfn3 で直接 IDMA 投入 (mncore2/lj_asm_exec.hpp)
  カーネルは NPASS = 1,2,4,8,16,32 の版を持ち、必要パス数以上の最小版を選ぶ
  (32 を超える分は 32 パス版を繰り返す)。MNCL 版は 1 プロセス 1 版に固定
  (LJExecutor::fixed_variant() 参照)。
===========================================================================*/
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <cstring>
#include <sys/stat.h>
#include <vector>

#include "lj_layout.hpp"

namespace mncore2 {

struct LJUnit {
  int i, j, chunk;
  double dm[3];
};

/* デバイス実行部の抽象 */
struct LJExecutor {
  virtual ~LJExecutor() {}
  virtual std::string name() const = 0;
  virtual std::vector<int> variants() const = 0;  // 利用可能な NPASS
  virtual void run(int npass, const LJLayout& L, const double* in, double* out) = 0;
  /* 配置オプション (ASM 版: 定数ブロック 32 語 + PDM 連続配置) */
  virtual int extra_lw() const { return 0; }
  virtual bool flat() const { return false; }
  virtual void fill_consts(const LJLayout&, double*) const {}
  /* true: 1 プロセスで使うパス数版を 1 つに固定する (初回呼び出し時に
     必要パス数 x1.25 以上の最小版を選び、以後はそれを必要回数起動する)。
     MNCL 版で使用: SDK 0.6 の MNCL 実機ランタイムでは、1 プロセスで 2 つ目の
     カーネルプログラムをロードすると (先の版を解放した後でも) 結果が壊れる
     ことを実機で確認した。同一カーネルの繰り返し起動は正常。 */
  virtual bool fixed_variant() const { return false; }
  /* パイプライン実行 (ASM 版, asm_device.hpp 参照)。pipelined() が true のとき compute() は
     run() の代わりに  p_put → p_exec → (ホスト処理) → p_wait → p_get  を起動ごとに呼び、
     最後に p_finish。出力は p_raw(buf) のビッグエンディアン生データ */
  virtual bool pipelined() const { return false; }
  virtual void p_put(int, const LJLayout&, const double*) {}
  virtual void p_exec(int) {}
  virtual void p_wait() {}
  virtual void p_get(int, const LJLayout&, int) {}
  virtual void p_finish() {}
  virtual const uint64_t* p_raw(int) const { return nullptr; }
};

/* デバイス (ビッグエンディアン) の長語 → ホスト倍精度 */
static inline double lj_be2d(uint64_t v) {
  v = __builtin_bswap64(v);
  double d;
  std::memcpy(&d, &v, 8);
  return d;
}

inline bool file_exists(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0;
}

class LJForceMN {
 public:
  double t_pack = 0, t_dev = 0, t_unpack = 0;
  long ncalls = 0, nlaunch = 0, npass_total = 0, nunit_total = 0;

  void init(int natom, std::unique_ptr<LJExecutor> ex) {
    natom_ = natom;
    nchunk_ = (natom + LANES - 1) / LANES;
    ex_ = std::move(ex);
    vlist_ = ex_->variants();
    std::sort(vlist_.begin(), vlist_.end());
    if (vlist_.empty()) {
      fprintf(stderr, "[mncore2] no kernel variants available for natom=%d\n", natom);
      std::exit(3);
    }
  }
  int nchunk() const { return nchunk_; }
  std::string name() const { return ex_ ? ex_->name() : "none"; }

  /* lab: [N][natom][3] (分子重心基準の lab 座標)。res: units*NQ */
  void compute(const double* lab, const std::vector<LJUnit>& units, std::vector<double>& res) {
    using clk = std::chrono::steady_clock;
    ncalls++;
    size_t nu = units.size();
    res.assign(nu * NQ, 0.0);
    nunit_total += (long)nu;
    if (ex_->pipelined()) {
      compute_pipelined(lab, units, res);
      return;
    }
    size_t done = 0;
    while (done < nu) {
      size_t left_pass = (nu - done + UNITS_PER_PASS - 1) / UNITS_PER_PASS;
      int np = choose(left_pass);
      Slot& s = slot(np);
      size_t take = std::min(nu - done, (size_t)np * UNITS_PER_PASS);
      auto t0 = clk::now();
      pack(s, lab, units, done, take);
      auto t1 = clk::now();
      ex_->run(np, s.L, s.in.data(), s.out.data());
      auto t2 = clk::now();
      const double* o = s.out.data();
      unpack(s, done, take, res, [o](size_t i) { return o[i]; });
      auto t3 = clk::now();
      t_pack += std::chrono::duration<double>(t1 - t0).count();
      t_dev += std::chrono::duration<double>(t2 - t1).count();
      t_unpack += std::chrono::duration<double>(t3 - t2).count();
      nlaunch++;
      npass_total += np;
      done += take;
    }
  }

 private:
  /* パイプライン実行: 起動 k のデバイス処理 (IDMA) 中に、起動 k-1 の unpack と
     起動 k+1 の pack をホストで行う (結果は逐次版とビット一致) */
  void compute_pipelined(const double* lab, const std::vector<LJUnit>& units, std::vector<double>& res) {
    using clk = std::chrono::steady_clock;
    struct Launch {
      int np;
      size_t first, take;
    };
    std::vector<Launch> plan;
    const size_t nu = units.size();
    for (size_t done = 0; done < nu;) {
      size_t left_pass = (nu - done + UNITS_PER_PASS - 1) / UNITS_PER_PASS;
      int np = choose(left_pass);
      size_t take = std::min(nu - done, (size_t)np * UNITS_PER_PASS);
      plan.push_back({np, done, take});
      done += take;
    }
    const size_t nl = plan.size();
    if (nl == 0) return;
    auto tick = [](clk::time_point& t) {
      auto n = clk::now();
      double d = std::chrono::duration<double>(n - t).count();
      t = n;
      return d;
    };
    auto unpack_k = [&](size_t k) {
      const uint64_t* r = ex_->p_raw((int)(k & 1));
      unpack(slot(plan[k].np), plan[k].first, plan[k].take, res, [r](size_t i) { return lj_be2d(r[i]); });
    };
    auto t = clk::now();
    pack(slot(plan[0].np), lab, units, plan[0].first, plan[0].take);
    t_pack += tick(t);
    for (size_t k = 0; k < nl; k++) {
      Slot& s = slot(plan[k].np);
      ex_->p_put(plan[k].np, s.L, s.in.data());  // 直前の get(k-1) の完了も待つ
      ex_->p_exec(plan[k].np);
      t_dev += tick(t);
      if (k > 0) {
        unpack_k(k - 1);
        t_unpack += tick(t);
      }
      if (k + 1 < nl) {
        pack(slot(plan[k + 1].np), lab, units, plan[k + 1].first, plan[k + 1].take);
        t_pack += tick(t);
      }
      ex_->p_wait();
      ex_->p_get(plan[k].np, s.L, (int)(k & 1));
      t_dev += tick(t);
      nlaunch++;
      npass_total += plan[k].np;
    }
    ex_->p_finish();
    t_dev += tick(t);
    unpack_k(nl - 1);
    t_unpack += tick(t);
  }

  struct Slot {
    LJLayout L;
    std::vector<double> in, out;
    size_t live = 0;  // 前回書き込んだ live unit 数
  };
  int natom_ = 0, nchunk_ = 1;
  std::unique_ptr<LJExecutor> ex_;
  std::vector<int> vlist_;
  std::map<int, Slot> slots_;

  int cur_np_ = 0;
  int choose(size_t need) {
    int np = vlist_.back();
    for (int v : vlist_)
      if ((size_t)v >= need) { np = v; break; }
    if (ex_->fixed_variant()) {
      if (cur_np_ == 0) {
        size_t want = need + (need + 3) / 4;
        cur_np_ = vlist_.back();
        for (int v : vlist_)
          if ((size_t)v >= want) { cur_np_ = v; break; }
      }
      return cur_np_;
    }
    return np;
  }
  Slot& slot(int np) {
    auto it = slots_.find(np);
    if (it != slots_.end()) return it->second;
    Slot& s = slots_[np];
    s.L.setup(natom_, np, ex_->extra_lw(), ex_->flat());
    s.in.assign(s.L.in_total_lw(), 0.0);
    s.out.assign(s.L.out_total_lw(), 0.0);
    for (int p = 0; p < np; p++)
      for (int u = 0; u < UNITS_PER_PASS; u++) write_dummy(s, p, u);
    ex_->fill_consts(s.L, s.in.data());
    s.live = 0;
    return s;
  }
  void write_dummy(Slot& s, int p, int u) {
    const LJLayout& L = s.L;
    size_t base = L.in_base(p, u >> 5);
    for (int lane = 0; lane < LANES; lane++)
      for (int k = 0; k < 3; k++)
        s.in[base + L.a_off[((size_t)u * LANES + lane) * 3 + k]] = (k == 0) ? FAR_COORD : 0.0;
    for (int b = 0; b < natom_; b++)
      for (int k = 0; k < 3; k++)
        s.in[base + L.b_off[((size_t)u * natom_ + b) * 3 + k]] = (k == 0) ? -FAR_COORD : 0.0;
  }
  void pack(Slot& s, const double* lab, const std::vector<LJUnit>& units, size_t first, size_t n) {
    const LJLayout& L = s.L;
#pragma omp parallel for schedule(static)
    for (long t = 0; t < (long)n; t++) {
      const LJUnit& un = units[first + t];
      int p = (int)(t / UNITS_PER_PASS), u = (int)(t % UNITS_PER_PASS);
      size_t base = L.in_base(p, u >> 5);
      const double* li = lab + (size_t)un.i * natom_ * 3;
      const double* lj = lab + (size_t)un.j * natom_ * 3;
      const unsigned* ao = &L.a_off[(size_t)u * LANES * 3];
      for (int lane = 0; lane < LANES; lane++) {
        int a = un.chunk * LANES + lane;
        if (a < natom_) {
          s.in[base + ao[lane * 3 + 0]] = li[a * 3 + 0];
          s.in[base + ao[lane * 3 + 1]] = li[a * 3 + 1];
          s.in[base + ao[lane * 3 + 2]] = li[a * 3 + 2];
        } else {
          s.in[base + ao[lane * 3 + 0]] = FAR_COORD;
          s.in[base + ao[lane * 3 + 1]] = 0.0;
          s.in[base + ao[lane * 3 + 2]] = 0.0;
        }
      }
      const unsigned* bo = &L.b_off[(size_t)u * natom_ * 3];
      for (int b = 0; b < natom_; b++) {
        s.in[base + bo[b * 3 + 0]] = un.dm[0] + lj[b * 3 + 0];
        s.in[base + bo[b * 3 + 1]] = un.dm[1] + lj[b * 3 + 1];
        s.in[base + bo[b * 3 + 2]] = un.dm[2] + lj[b * 3 + 2];
      }
    }
    for (size_t t = n; t < s.live; t++) write_dummy(s, (int)(t / UNITS_PER_PASS), (int)(t % UNITS_PER_PASS));
    s.live = n;
  }
  /* out(i): 出力配列の i 語目 (ホスト倍精度) を返す関数 */
  template <class Out>
  void unpack(const Slot& s, size_t first, size_t n, std::vector<double>& res, Out out) const {
    const LJLayout& L = s.L;
#pragma omp parallel for schedule(static)
    for (long t = 0; t < (long)n; t++) {
      int p = (int)(t / UNITS_PER_PASS), u = (int)(t % UNITS_PER_PASS);
      size_t base = L.out_base(p, u >> 5);
      const unsigned* oo = &L.o_off[(size_t)u * NQ * 4];
      double* r = &res[(first + t) * NQ];
      for (int q = 0; q < NQ; q++)
        r[q] = (out(base + oo[q * 4 + 0]) + out(base + oo[q * 4 + 1])) +
               (out(base + oo[q * 4 + 2]) + out(base + oo[q * 4 + 3]));
    }
  }
};

/* ───────────── MNCL 実行部 ───────────── */
#ifdef MNCORE2_USE_MNCL
}  // namespace mncore2
#include "mncl_rt.hpp"
namespace mncore2 {

class LJExecMNCL : public LJExecutor {
 public:
  LJExecMNCL(int natom, const std::string& kdir, bool force_emu) : natom_(natom), kdir_(kdir) {
    rt_.init(force_emu);
    for (int np : {1, 2, 4, 8, 16, 32})
      if (file_exists(path(np))) avail_.push_back(np);
  }
  ~LJExecMNCL() override {
    release_all();
    rt_.finish();
  }
  std::string name() const override {
    return std::string("MNCL C kernel on ") + rt_.device_name() + (rt_.emu ? " (emulator)" : "");
  }
  std::vector<int> variants() const override { return avail_; }
  bool fixed_variant() const override { return true; }
  void run(int np, const LJLayout& L, const double* in, double* out) override {
    K& k = get(np, L);
    rt_.write(k.din, in, L.in_total_lw() * 8);
    rt_.run(k.k);
    rt_.read(k.dout, out, L.out_total_lw() * 8);
  }
  bool emulator() const { return rt_.emu; }

 private:
  struct K {
    cl_kernel k;
    cl_program prog;
    cl_mem din, dout;
  };
  int natom_;
  std::string kdir_;
  MnclRt rt_;
  std::vector<int> avail_;
  std::map<int, K> k_;
  std::string path(int np) const {
    return kdir_ + "/lj_force_n" + std::to_string(natom_) + "_p" + std::to_string(np) + ".bin";
  }
  void release_all() {
    for (auto& kv : k_) {
      clReleaseMemObject(kv.second.din);
      clReleaseMemObject(kv.second.dout);
      clReleaseKernel(kv.second.k);
      clReleaseProgram(kv.second.prog);
    }
    k_.clear();
  }
  K& get(int np, const LJLayout& L) {
    auto it = k_.find(np);
    if (it != k_.end()) return it->second;
    release_all();  // 常に 1 版だけをロードしておく (fixed_variant() の注記参照)
    K k;
    k.k = rt_.load(path(np), "lj_force", &k.prog);
    k.din = rt_.buf(L.in_total_lw() * 8);
    k.dout = rt_.buf(L.out_total_lw() * 8);
    MnclRt::arg(k.k, 0, k.din);
    MnclRt::arg(k.k, 1, k.dout);
    return k_[np] = k;
  }
};
#endif

}  // namespace mncore2
