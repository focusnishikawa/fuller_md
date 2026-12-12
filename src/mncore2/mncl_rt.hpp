// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2025, Takeshi Nishikawa
/*===========================================================================
  mncore2/mncl_rt.hpp
  MNCL (MN-Core HPCSDK の OpenCL 風 API) の最小ホスト側ラッパ。
  - 実機 (CL_DEVICE_TYPE_ACCELERATOR) が無ければエミュレータへフォールバック
  - カーネルバイナリ (mnclc 出力 .bin) の読み込み・バッファ確保・起動
===========================================================================*/
#pragma once
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "mncl/host/cl/cl.h"
#include "mncl/host/cl/constants.h"

#define MNCL_CHECK(x)                                                     \
  do {                                                                    \
    cl_int _s = (x);                                                      \
    if (_s != CL_SUCCESS) {                                               \
      fprintf(stderr, "MNCL error %d at %s:%d: %s\n", (int)_s, __FILE__,  \
              __LINE__, #x);                                              \
      std::exit(3);                                                       \
    }                                                                     \
  } while (0)

namespace mncore2 {

struct MnclRt {
  cl_platform_id platform{};
  cl_device_id device{};
  cl_context ctx{};
  cl_command_queue q{};
  bool emu = false;
  bool ready = false;

  void init(bool force_emu) {
    MNCL_CHECK(clGetPlatformIDs(1, &platform, nullptr));
    cl_uint n = 0;
    cl_int st = CL_DEVICE_NOT_FOUND;
    if (!force_emu) st = clGetDeviceIDs(platform, CL_DEVICE_TYPE_ACCELERATOR, 0, nullptr, &n);
    emu = force_emu || st != CL_SUCCESS || n == 0;
    cl_device_type t = emu ? CL_DEVICE_TYPE_EMU_MNCORE2 : CL_DEVICE_TYPE_ACCELERATOR;
    MNCL_CHECK(clGetDeviceIDs(platform, t, 0, nullptr, &n));
    std::vector<cl_device_id> d(n);
    MNCL_CHECK(clGetDeviceIDs(platform, t, n, d.data(), nullptr));
    device = d[0];
    cl_int s;
    ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &s);
    MNCL_CHECK(s);
    q = clCreateCommandQueue(ctx, device, 0, &s);
    MNCL_CHECK(s);
    ready = true;
  }
  std::string device_name() const {
    char name[256] = {0};
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name), name, nullptr);
    return std::string(name);
  }
  cl_kernel load(const std::string& path, const std::string& kname, cl_program* prog_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "[mncore2] cannot open kernel binary: %s\n", path.c_str()); std::exit(3); }
    std::vector<unsigned char> b((std::istreambuf_iterator<char>(f)), {});
    size_t len = b.size();
    const unsigned char* p = b.data();
    cl_int s;
    cl_program prog = clCreateProgramWithBinary(ctx, 1, &device, &len, &p, nullptr, &s);
    MNCL_CHECK(s);
    cl_kernel k = clCreateKernel(prog, kname.c_str(), &s);
    MNCL_CHECK(s);
    if (prog_out) *prog_out = prog;
    return k;
  }
  cl_mem buf(size_t bytes) {
    cl_int s;
    cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, nullptr, &s);
    MNCL_CHECK(s);
    return m;
  }
  void write(cl_mem m, const void* p, size_t bytes) {
    MNCL_CHECK(clEnqueueWriteBuffer(q, m, true, 0, bytes, p, 0, nullptr, nullptr));
  }
  void read(cl_mem m, void* p, size_t bytes) {
    MNCL_CHECK(clEnqueueReadBuffer(q, m, true, 0, bytes, p, 0, nullptr, nullptr));
  }
  static void arg(cl_kernel k, int i, cl_mem m) { MNCL_CHECK(clSetKernelArg(k, i, sizeof(cl_mem), &m)); }
  void run(cl_kernel k) {
    cl_event e = nullptr;
    MNCL_CHECK(clEnqueueTask(q, k, 0, nullptr, &e));
    MNCL_CHECK(clWaitForEvents(1, &e));
    clReleaseEvent(e);
  }
  void finish() {
    if (!ready) return;
    clFinish(q);
    clReleaseCommandQueue(q);
    clReleaseContext(ctx);
    ready = false;
  }
};

}  // namespace mncore2
