// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2025, Takeshi Nishikawa
/*===========================================================================
  mncore2/compat/grape_pfn3/type/span.h
  /usr/include/gpfn3-loader.h が参照するが配布されていない
  grape_pfn3::type::span の宣言用代替ヘッダ。
  本プロジェクトは span を引数に取る関数を呼ばない (memory_t 版のみ使用) ため、
  宣言が通れば十分。レイアウトは (pointer, size) の一般的な形にしてある。
===========================================================================*/
#pragma once
#include <cstddef>

namespace grape_pfn3 {
namespace type {
template <class T, std::size_t Extent = static_cast<std::size_t>(-1)>
class span {
  T* p_ = nullptr;
  std::size_t n_ = 0;

 public:
  span() = default;
  span(T* p, std::size_t n) : p_(p), n_(n) {}
  T* data() const noexcept { return p_; }
  std::size_t size() const noexcept { return n_; }
};
}  // namespace type
}  // namespace grape_pfn3
