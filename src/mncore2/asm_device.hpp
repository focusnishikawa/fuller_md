// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2025, Takeshi Nishikawa
/*===========================================================================
  mncore2/asm_device.hpp
  アセンブリ版カーネルの実機投入 (libgpfn3 + libgpfn3-loader) の共通部。
  lj_asm_exec.hpp ([1][2][3]) と mm_asm_exec.hpp ([4][5]) から使う。

  1 回の起動 = 入力 put (DDMA → PDM) → 命令列 IDMA → 出力 get (DDMA ← PDM)。
  実機で確認した順序制約 (2 種類の実入力を交互に 8 起動ずつ投入し、全出力を照合):
    - put の後 IDMA の前、および IDMA の後 get の前にそれぞれ flush + wait が必要
      (どちらかを省くと 40 起動中 36 起動の出力が不正。1 回の flush にまとめるのも不可)
    - get の後の wait は省いても全出力が正しい: get と次の put は同じ DDMA チャネルに
      並び、次の put の flush + wait で get の完了 (コールバック実行) まで待てる
  これを使い、起動を put/exec/wait/get に分けて呼べるようにする (パイプライン実行):
    put(k) → exec(k) → [ホストで unpack(k-1), pack(k+1)] → wait → get(k) → put(k+1) ...

  デバイスの長語はバイト単位ビッグエンディアンなので、ホスト倍精度は送受信時に
  バイト順を反転する。put では並列にコピー時反転し、get した生データは
  (コールバック内で自前バッファへ複写した後) 呼び出し側が読み出し時に反転する。

  ビルド: ホストの g++ で -Isrc/mncore2/compat -lgpfn3-loader -lgpfn3 -lnuma -lpthread
  デバイス名は環境変数 MNCORE2_DEVICE (既定 mnc2p1s0)。
===========================================================================*/
#pragma once
#include <gpfn3-loader.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

namespace mncore2 {

/* デバイス (ビッグエンディアン) の長語 → ホスト倍精度 */
static inline double be2d(uint64_t v) {
  v = __builtin_bswap64(v);
  double d;
  std::memcpy(&d, &v, 8);
  return d;
}

class AsmDevice {
 public:
  struct Kern {
    std::vector<char> inst;
    unsigned steps = 0;
  };

  AsmDevice() {
    const char* dn = getenv("MNCORE2_DEVICE");
    devname_ = dn ? dn : "mnc2p1s0";
    dev_ = gpfn3_get_device_id_from_name(devname_.c_str());
    if (dev_ == GPFN3_INVALID_DEVICE_ID) {
      fprintf(stderr, "[mncore2] device %s not found\n", devname_.c_str());
      std::exit(3);
    }
    if (gpfn3_lock_device(dev_, GPFN3_LOCK_TRY_EXCLUSIVE) != GPFN3_SUCCESS) {
      fprintf(stderr, "[mncore2] device %s is busy (lock failed)\n", devname_.c_str());
      std::exit(3);
    }
    cfg_.fp_log = stderr;
    cfg_.silence = 0xff;
    cfg_.load_default(dev_);
    cfg_.setup_maben(dev_);
    ex_ = new loader::executor(dev_, cfg_);
    for (auto& r : ready_) r.store(false);
  }
  ~AsmDevice() {
    delete ex_;
    gpfn3_unlock_device(dev_);
    gpfn3_close_device(dev_);
  }
  AsmDevice(const AsmDevice&) = delete;
  AsmDevice& operator=(const AsmDevice&) = delete;

  const std::string& devname() const { return devname_; }

  /* <path>.idma.dat / <path>.idma.inst.txt を読み込む (キャッシュ) */
  const Kern& kernel(const std::string& path) {
    auto it = k_.find(path);
    if (it != k_.end()) return it->second;
    Kern k;
    std::ifstream f(path + ".idma.dat", std::ios::binary);
    k.inst.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    unsigned q = 0;
    FILE* fp = fopen((path + ".idma.inst.txt").c_str(), "r");
    if (!fp || fscanf(fp, "IDMA %u/%u", &k.steps, &q) != 2 || k.inst.empty()) {
      fprintf(stderr, "[mncore2] bad kernel %s\n", path.c_str());
      std::exit(3);
    }
    fclose(fp);
    return k_[path] = std::move(k);
  }

  /* 入力 nin 語を PDM(group 0) 先頭へ書き、完了まで待つ (直前に投入した get の完了も含む) */
  void put(const double* in, size_t nin) {
    auto m = ex_->allocate(nin * 8);
    uint64_t* dst = reinterpret_cast<uint64_t*>(m.get());
    const uint64_t* src = reinterpret_cast<const uint64_t*>(in);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)nin; i++) dst[i] = __builtin_bswap64(src[i]);
    m.barrier_to_device();
    ex_->ddma_put_async(GPFN3_DMA_CHANNEL_CH0, 0, 0, 0, std::move(m));
    ex_->flush_async();
    ex_->wait_flush();
  }
  /* 命令列を IDMA で投入する (待たない: wait() で完了を待つ) */
  void exec(const Kern& k) {
    auto im = ex_->allocate(k.inst.size());
    std::memcpy(im.get(), k.inst.data(), k.inst.size());
    im.barrier_to_device();
    ex_->idma_async(k.steps, std::move(im));
    ex_->flush_async();
  }
  void wait() { ex_->wait_flush(); }
  /* 出力 nout 語 (PDM 長語アドレス addr から) をバッファ buf (0/1) へ受け取る。
     投入のみ: 次の put() か finish() で完了する。結果は raw(buf) (ビッグエンディアン生データ) */
  void get(uint64_t addr, size_t nout, int buf) {
    ready_[buf].store(false);
    auto g = ex_->allocate(nout * 8);
    ex_->ddma_get_async(GPFN3_DMA_CHANNEL_CH0, 0, 0, addr, std::move(g),
                        [this, buf, nout](GPFN3_DMA_CHANNEL, uint64_t, loader::memory_t r) {
                          // loader のメモリはコールバック内で手放す (外で保持すると終了時に二重解放になる)
                          r.barrier_from_device();
                          raw_[buf].resize(nout);
                          std::memcpy(raw_[buf].data(), r.get(), nout * 8);
                          ready_[buf].store(true);
                        });
  }
  void finish() {
    ex_->flush_async();
    ex_->wait_flush();
  }
  const uint64_t* raw(int buf) const {
    if (!ready_[buf].load()) {
      fprintf(stderr, "[mncore2] internal error: output buffer %d not ready\n", buf);
      std::exit(4);
    }
    return raw_[buf].data();
  }

  /* 同期実行 (1 起動を完了まで行い、out にホスト倍精度で返す) */
  void run_sync(const Kern& k, const double* in, size_t nin, double* out, uint64_t out_addr, size_t nout) {
    put(in, nin);
    exec(k);
    wait();
    get(out_addr, nout, 0);
    finish();
    const uint64_t* r = raw(0);
    for (size_t i = 0; i < nout; i++) out[i] = be2d(r[i]);
  }

 private:
  std::string devname_;
  gpfn3_device_id_t dev_ = GPFN3_INVALID_DEVICE_ID;
  loader::config cfg_;
  loader::executor* ex_ = nullptr;
  std::map<std::string, Kern> k_;
  std::vector<uint64_t> raw_[2];
  std::atomic<bool> ready_[2];
};

}  // namespace mncore2
