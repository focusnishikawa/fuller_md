// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2025, Takeshi Nishikawa
/*===========================================================================
  mncore2/mm_backend.hpp
  [4] 分子力学 (MMMD) 版: LJ 分子間力の MN-Core 2 オフロード (ホスト側)

  ホスト:
    1. 分子ごとの局所座標 l_a = mimg(pos_a - pos_先頭原子) - 平均 と重心 com を作る
       (原子は個別に周期境界で折り返されているので分子内でも最小像で繋ぐ)
    2. 分子ペア (I,J), I!=J で |mimg(com_J - com_I)| <= RCUT + 2 Rmax のものを
       unit (I,J,チャンク c) として列挙 (両方向)
    3. 近傍リスト (half list, MAX_LJ_NEIGH 打ち切り) から原子ごとの last を作り、
       mm_layout.hpp の X/Y 値で打ち切りを再現
    4. デバイス出力の原子ごとの力を F に加算、E/Cnt/W の部分和を 0.5 倍して集約
  デバイス実行部: MNCL 版 (mm_lj_kernel.c) / アセンブリ版 (mm_asm_exec.hpp)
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

#include "mm_layout.hpp"

namespace mncore2 {

struct MMUnit {
  int I, J, chunk;
  double dm[3];
};

/* LJ パラメータとカーネル名 ([4] MMMD と [5] AIREBO で共用) */
struct MMParams {
  double sigma = 3.431, eps = 2.635e-3;
  int ns = 5;                       // 部分和の量数 (5: 対角ビリアル, 8: 全ビリアル)
  std::string mncl_prefix = "mm_lj", asm_prefix = "mm_lj_asm";
  static MMParams mmmd() { return MMParams(); }
  static MMParams airebo() {
    MMParams p;
    p.sigma = 3.40;
    p.eps = 2.84e-3;
    p.ns = 8;
    p.mncl_prefix = "ab_lj";
    p.asm_prefix = "ab_lj_asm";
    return p;
  }
};

struct MMExecutor {
  virtual ~MMExecutor() {}
  virtual std::string name() const = 0;
  virtual std::vector<int> variants() const = 0;
  virtual void run(int npass, const MMLayout& L, const double* in, double* out) = 0;
  virtual int extra_lw() const { return 0; }
  virtual bool flat() const { return false; }
  virtual void fill_consts(const MMLayout&, double*) const {}
  /* true: 1 プロセス 1 パス数版に固定 (MNCL 版。lj_backend.hpp の注記参照) */
  virtual bool fixed_variant() const { return false; }
  virtual int ns() const { return 5; }
  /* パイプライン実行 (ASM 版, asm_device.hpp 参照)。pipelined() が true のとき compute() は
     run() の代わりに  p_put → p_exec → (ホスト処理) → p_wait → p_get  を起動ごとに呼び、
     最後に p_finish。出力は p_raw(buf) のビッグエンディアン生データ (mm_be2d で読む) */
  virtual bool pipelined() const { return false; }
  virtual void p_put(int, const MMLayout&, const double*) {}
  virtual void p_exec(int) {}
  virtual void p_wait() {}
  virtual void p_get(int, const MMLayout&, int) {}
  virtual void p_finish() {}
  virtual const uint64_t* p_raw(int) const { return nullptr; }
};

/* デバイス (ビッグエンディアン) の長語 → ホスト倍精度 */
static inline double mm_be2d(uint64_t v) {
  v = __builtin_bswap64(v);
  double d;
  std::memcpy(&d, &v, 8);
  return d;
}

inline bool mm_file_exists(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0;
}

class MMForceMN {
 public:
  double t_prep = 0, t_pack = 0, t_dev = 0, t_unpack = 0;
  long ncalls = 0, nlaunch = 0, npass_total = 0, nunit_total = 0;

  void init(int natom, int nmol, std::unique_ptr<MMExecutor> ex) {
    natom_ = natom;
    nmol_ = nmol;
    nchunk_ = (natom + MM_LANES - 1) / MM_LANES;
    ex_ = std::move(ex);
    vlist_ = ex_->variants();
    std::sort(vlist_.begin(), vlist_.end());
    if (vlist_.empty()) {
      fprintf(stderr, "[mncore2] no MM kernel variants available for natom=%d\n", natom);
      std::exit(3);
    }
    lab_.assign((size_t)nmol * natom * 3, 0.0);
    com_.assign((size_t)nmol * 3, 0.0);
    last_.assign((size_t)nmol * natom, 0.0);
  }
  int nchunk() const { return nchunk_; }
  std::string name() const { return ex_ ? ex_->name() : "none"; }
  const std::vector<MMUnit>& units() const { return units_; }

  /* LJ 分子間力を F に加算、vir9 の対角に加算し、LJ エネルギーを返す。
     rcut: LJ カットオフ, vshift: 1 ペアあたりのシフト, nlc/nll/maxn: 元コードの近傍リスト */
  double compute(const double* pos, const double* h, const double* hi, const int* nlc, const int* nll, int maxn,
                 double rcut, double vshift, double* F, double* vir9) {
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    ncalls++;
    prepare(pos, h, hi, nlc, nll, maxn, rcut);
    auto t1 = clk::now();
    t_prep += std::chrono::duration<double>(t1 - t0).count();
    size_t nu = units_.size();
    nunit_total += (long)nu;
    double E = 0, C = 0, W[6] = {0, 0, 0, 0, 0, 0};
    if (ex_->pipelined()) {
      compute_pipelined(F, E, C, W);
    } else {
    size_t done = 0;
    while (done < nu) {
      size_t left_pass = (nu - done + MM_UNITS_PER_PASS - 1) / MM_UNITS_PER_PASS;
      int np = choose(left_pass);
      Slot& s = slot(np);
      size_t take = std::min(nu - done, (size_t)np * MM_UNITS_PER_PASS);
      auto a = clk::now();
      pack(s, done, take);
      auto b = clk::now();
      ex_->run(np, s.L, s.in.data(), s.out.data());
      auto c = clk::now();
      const double* o = s.out.data();
      unpack(s, done, take, F, E, C, W, [o](size_t i) { return o[i]; });
      auto d = clk::now();
      t_pack += std::chrono::duration<double>(b - a).count();
      t_dev += std::chrono::duration<double>(c - b).count();
      t_unpack += std::chrono::duration<double>(d - c).count();
      nlaunch++;
      npass_total += np;
      done += take;
    }
    }
    vir9[0] += 0.5 * W[0];
    vir9[4] += 0.5 * W[1];
    vir9[8] += 0.5 * W[2];
    if (ex_->ns() >= 8) {  // 全ビリアル (対称)
      vir9[1] += 0.5 * W[3];
      vir9[3] += 0.5 * W[3];
      vir9[2] += 0.5 * W[4];
      vir9[6] += 0.5 * W[4];
      vir9[5] += 0.5 * W[5];
      vir9[7] += 0.5 * W[5];
    }
    return 0.5 * (E - vshift * C);
  }

 private:
  /* パイプライン実行: 起動 k のデバイス処理 (IDMA) 中に、起動 k-1 の unpack と
     起動 k+1 の pack をホストで行う。unpack の順序は逐次版と同じなので結果はビット一致 */
  void compute_pipelined(double* F, double& E, double& C, double* W) {
    using clk = std::chrono::steady_clock;
    struct Launch {
      int np;
      size_t first, take;
    };
    std::vector<Launch> plan;
    const size_t nu = units_.size();
    for (size_t done = 0; done < nu;) {
      size_t left_pass = (nu - done + MM_UNITS_PER_PASS - 1) / MM_UNITS_PER_PASS;
      int np = choose(left_pass);
      size_t take = std::min(nu - done, (size_t)np * MM_UNITS_PER_PASS);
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
      unpack(slot(plan[k].np), plan[k].first, plan[k].take, F, E, C, W, [r](size_t i) { return mm_be2d(r[i]); });
    };
    auto t = clk::now();
    pack(slot(plan[0].np), plan[0].first, plan[0].take);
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
        pack(slot(plan[k + 1].np), plan[k + 1].first, plan[k + 1].take);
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
    MMLayout L;
    std::vector<double> in, out;
    size_t live = 0;
  };
  int natom_ = 0, nmol_ = 0, nchunk_ = 1, cur_np_ = 0;
  std::unique_ptr<MMExecutor> ex_;
  std::vector<int> vlist_;
  std::map<int, Slot> slots_;
  std::vector<double> lab_, com_, last_;
  std::vector<MMUnit> units_;

  static void mimg(double& dx, double& dy, double& dz, const double* hi, const double* h) {
    double s0 = hi[0] * dx + hi[1] * dy + hi[2] * dz, s1 = hi[3] * dx + hi[4] * dy + hi[5] * dz,
           s2 = hi[6] * dx + hi[7] * dy + hi[8] * dz;
    s0 -= round(s0);
    s1 -= round(s1);
    s2 -= round(s2);
    dx = h[0] * s0 + h[1] * s1 + h[2] * s2;
    dy = h[3] * s0 + h[4] * s1 + h[5] * s2;
    dz = h[6] * s0 + h[7] * s1 + h[8] * s2;
  }

  void prepare(const double* pos, const double* h, const double* hi, const int* nlc, const int* nll, int maxn,
               double rcut) {
    const int na = natom_;
    double rmax = 0.0;
#pragma omp parallel for schedule(static) reduction(max : rmax)
    for (int m = 0; m < nmol_; m++) {
      const double* p0 = pos + (size_t)m * na * 3;
      double* l = &lab_[(size_t)m * na * 3];
      double c[3] = {0, 0, 0};
      for (int a = 0; a < na; a++) {
        double dx = p0[a * 3] - p0[0], dy = p0[a * 3 + 1] - p0[1], dz = p0[a * 3 + 2] - p0[2];
        mimg(dx, dy, dz, hi, h);
        l[a * 3] = dx;
        l[a * 3 + 1] = dy;
        l[a * 3 + 2] = dz;
        c[0] += dx;
        c[1] += dy;
        c[2] += dz;
      }
      for (int k = 0; k < 3; k++) c[k] /= na;
      for (int a = 0; a < na; a++) {
        for (int k = 0; k < 3; k++) l[a * 3 + k] -= c[k];
        double r2 = l[a * 3] * l[a * 3] + l[a * 3 + 1] * l[a * 3 + 1] + l[a * 3 + 2] * l[a * 3 + 2];
        rmax = std::max(rmax, std::sqrt(r2));
      }
      for (int k = 0; k < 3; k++) com_[m * 3 + k] = p0[k] + c[k];
      for (int a = 0; a < na; a++) {
        int x = m * na + a;
        last_[x] = (nlc[x] >= maxn) ? (double)nll[(size_t)x * maxn + maxn - 1] : MM_LAST_INF;
      }
    }
    const double rlim = rcut + 2.0 * rmax + 1e-6, rlim2 = rlim * rlim;
    units_.clear();
    for (int I = 0; I < nmol_; I++)
      for (int J = 0; J < nmol_; J++) {
        if (I == J) continue;
        double dx = com_[J * 3] - com_[I * 3], dy = com_[J * 3 + 1] - com_[I * 3 + 1],
               dz = com_[J * 3 + 2] - com_[I * 3 + 2];
        mimg(dx, dy, dz, hi, h);
        if (dx * dx + dy * dy + dz * dz > rlim2) continue;
        for (int c = 0; c < nchunk_; c++) units_.push_back({I, J, c, {dx, dy, dz}});
      }
  }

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
    s.L.setup(natom_, np, ex_->extra_lw(), ex_->flat(), ex_->ns());
    s.in.assign(s.L.in_total_lw(), 0.0);
    s.out.assign(s.L.out_total_lw(), 0.0);
    for (int p = 0; p < np; p++)
      for (int u = 0; u < MM_UNITS_PER_PASS; u++) write_dummy(s, p, u);
    ex_->fill_consts(s.L, s.in.data());
    s.live = 0;
    return s;
  }
  void write_dummy(Slot& s, int p, int u) {
    const MMLayout& L = s.L;
    size_t base = L.in_base(p, u >> 5);
    for (int lane = 0; lane < MM_LANES; lane++)
      for (int k = 0; k < MM_NA; k++)
        s.in[base + L.a_off[((size_t)u * MM_LANES + lane) * MM_NA + k]] = (k == 0) ? MM_FAR : 0.0;
    for (int b = 0; b < natom_; b++)
      for (int k = 0; k < MM_NB; k++)
        s.in[base + L.b_off[((size_t)u * natom_ + b) * MM_NB + k]] = (k == 0) ? -MM_FAR : 0.0;
  }
  void pack(Slot& s, size_t first, size_t n) {
    const MMLayout& L = s.L;
    const int na = natom_;
#pragma omp parallel for schedule(static)
    for (long t = 0; t < (long)n; t++) {
      const MMUnit& un = units_[first + t];
      int p = (int)(t / MM_UNITS_PER_PASS), u = (int)(t % MM_UNITS_PER_PASS);
      size_t base = L.in_base(p, u >> 5);
      const double* li = &lab_[(size_t)un.I * na * 3];
      const double* lj = &lab_[(size_t)un.J * na * 3];
      const bool fwd = un.I < un.J;
      const double Ifirst = (double)un.I * na, Jfirst = (double)un.J * na;
      const unsigned* ao = &L.a_off[(size_t)u * MM_LANES * MM_NA];
      for (int lane = 0; lane < MM_LANES; lane++) {
        int a = un.chunk * MM_LANES + lane;
        double* d[4];
        for (int k = 0; k < 4; k++) d[k] = &s.in[base + ao[lane * MM_NA + k]];
        if (a < na) {
          *d[0] = li[a * 3];
          *d[1] = li[a * 3 + 1];
          *d[2] = li[a * 3 + 2];
          *d[3] = fwd ? last_[(size_t)un.I * na + a] - Jfirst : -(double)a;
        } else {
          *d[0] = MM_FAR;
          *d[1] = 0.0;
          *d[2] = 0.0;
          *d[3] = 0.0;
        }
      }
      const unsigned* bo = &L.b_off[(size_t)u * na * MM_NB];
      for (int b = 0; b < na; b++) {
        s.in[base + bo[b * 4 + 0]] = un.dm[0] + lj[b * 3];
        s.in[base + bo[b * 4 + 1]] = un.dm[1] + lj[b * 3 + 1];
        s.in[base + bo[b * 4 + 2]] = un.dm[2] + lj[b * 3 + 2];
        s.in[base + bo[b * 4 + 3]] = fwd ? (double)b : -(last_[(size_t)un.J * na + b] - Ifirst);
      }
    }
    for (size_t t = n; t < s.live; t++) write_dummy(s, (int)(t / MM_UNITS_PER_PASS), (int)(t % MM_UNITS_PER_PASS));
    s.live = n;
  }
  /* out(i): 出力配列の i 語目 (ホスト倍精度) を返す関数 */
  template <class Out>
  void unpack(const Slot& s, size_t first, size_t n, double* F, double& E, double& C, double* W, Out out) const {
    const MMLayout& L = s.L;
    const int na = natom_;
    for (size_t t = 0; t < n; t++) {
      const MMUnit& un = units_[first + t];
      int p = (int)(t / MM_UNITS_PER_PASS), u = (int)(t % MM_UNITS_PER_PASS);
      size_t base = L.out_base(p, u >> 5);
      const unsigned* fo = &L.f_off[(size_t)u * MM_LANES * 3];
      for (int lane = 0; lane < MM_LANES; lane++) {
        int a = un.chunk * MM_LANES + lane;
        if (a >= na) break;
        double* f = F + ((size_t)un.I * na + a) * 3;
        f[0] += out(base + fo[lane * 3 + 0]);
        f[1] += out(base + fo[lane * 3 + 1]);
        f[2] += out(base + fo[lane * 3 + 2]);
      }
      const int ns = L.ns;
      const unsigned* so = &L.s_off[(size_t)u * ns * 4];
      double q[MM_NS_MAX];
      for (int k = 0; k < ns; k++)
        q[k] = (out(base + so[k * 4 + 0]) + out(base + so[k * 4 + 1])) +
               (out(base + so[k * 4 + 2]) + out(base + so[k * 4 + 3]));
      E += q[0];
      C += q[1];
      for (int k = 2; k < ns; k++) W[k - 2] += q[k];
    }
  }
};

/* ───────────── MNCL 実行部 ───────────── */
#ifdef MNCORE2_USE_MNCL
}  // namespace mncore2
#include "mncl_rt.hpp"
namespace mncore2 {

class MMExecMNCL : public MMExecutor {
 public:
  MMExecMNCL(int natom, const std::string& kdir, bool force_emu, const MMParams& prm = MMParams())
      : natom_(natom), kdir_(kdir), prm_(prm) {
    rt_.init(force_emu);
    for (int np : {1, 2, 4, 8, 16, 32})
      if (mm_file_exists(path(np))) avail_.push_back(np);
  }
  ~MMExecMNCL() override {
    release_all();
    rt_.finish();
  }
  std::string name() const override {
    return std::string("MNCL C kernel on ") + rt_.device_name() + (rt_.emu ? " (emulator)" : "");
  }
  std::vector<int> variants() const override { return avail_; }
  bool fixed_variant() const override { return true; }
  int ns() const override { return prm_.ns; }
  void run(int np, const MMLayout& L, const double* in, double* out) override {
    K& k = get(np, L);
    rt_.write(k.din, in, L.in_total_lw() * 8);
    rt_.run(k.k);
    rt_.read(k.dout, out, L.out_total_lw() * 8);
  }

 private:
  struct K {
    cl_kernel k;
    cl_program prog;
    cl_mem din, dout;
  };
  int natom_;
  std::string kdir_;
  MMParams prm_;
  MnclRt rt_;
  std::vector<int> avail_;
  std::map<int, K> k_;
  std::string path(int np) const {
    return kdir_ + "/" + prm_.mncl_prefix + "_n" + std::to_string(natom_) + "_p" + std::to_string(np) + ".bin";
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
  K& get(int np, const MMLayout& L) {
    auto it = k_.find(np);
    if (it != k_.end()) return it->second;
    release_all();
    K k;
    k.k = rt_.load(path(np), "mm_lj", &k.prog);
    k.din = rt_.buf(L.in_total_lw() * 8);
    k.dout = rt_.buf(L.out_total_lw() * 8);
    MnclRt::arg(k.k, 0, k.din);
    MnclRt::arg(k.k, 1, k.dout);
    return k_[np] = k;
  }
};
#endif

}  // namespace mncore2
