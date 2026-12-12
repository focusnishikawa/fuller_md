#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025, Takeshi Nishikawa
#===========================================================================
#  Build_fuller_mncore2.sh
#  MN-Core 2 版 ([1]〜[5] の *_mncore2.cpp) のビルドスクリプト
#
#  実行環境ごとに作れるものだけを作る:
#    MN-Core SDK 0.6 コンテナ内 (mnclc, assemble3, pkg-config mncl):
#        MNCL 版実行ファイル, MNCL カーネル, アセンブリ版カーネル (VSM → 命令列)
#      例: apptainer exec mncore-sdk-full-0.6.sif bash Build_fuller_mncore2.sh
#    MN-Core 2 ホスト (/usr/include/gpfn3-loader.h, libgpfn3-loader.a):
#        アセンブリ版実行ファイル (*_asm)
#      例: bash Build_fuller_mncore2.sh core
#
#  使い方:
#    bash Build_fuller_mncore2.sh [target ...]
#      target: core | core_omp | full | mmmd | airebo | kernels | asm | all (既定: all)
#    環境変数:
#      NATOMS   カーネルを作る原子数 (既定: "60")   例: NATOMS="60 70 72 74 76 84"
#      NPASSES  MNCL カーネルのパス数版 (既定: "1 2 4 8 16 32")
#               アセンブリ版は PDM (4 MiB) に収まる 1..最大パス数を全部作る
#      KINDS    作るカーネルの種類 (既定: "lj mm ab")
#               lj = 剛体 LJ ([1][2][3]),  mm = 分子力学 LJ 原子力 ([4]),
#               ab = AIREBO の LJ 原子力 ([5], σ=3.40 ε=2.84e-3 全ビリアル)
#
#  出力: ../bin/ に実行ファイル、../bin/mncore2_kernels/ にカーネル
#    fuller_LJ_core_mncore2         [1] MNCL C 版
#    fuller_LJ_core_mncore2_asm     [1] アセンブリ版
#    ... (以下 [2]〜[5] 同様)
#===========================================================================
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${SRC_DIR}/../bin"
KDIR="${BIN_DIR}/mncore2_kernels"
MNCL_INC="${MNCL_PREFIX:-/opt/pfn/pfcomp/mncl}/include"
NATOMS="${NATOMS:-60}"
NPASSES="${NPASSES:-1 2 4 8 16 32}"
KINDS="${KINDS:-lj mm ab}"
# 種類ごとの設定: K_CSRC (MNCL ソース), K_ENT (エントリ), K_PRE (MNCL 出力接頭辞),
#   K_DEFS (MNCL 追加マクロ), K_GEN (ASM 生成器), K_GENOPT (生成器オプション), K_APRE (ASM 出力接頭辞)
kind_info() {
  K_DEFS=""; K_GENOPT=""
  case "$1" in
    lj) K_CSRC=lj_force_kernel.c; K_ENT=lj_force; K_PRE=lj_force; K_GEN=lj_force_asm_gen.py; K_APRE=lj_force_asm ;;
    mm) K_CSRC=mm_lj_kernel.c; K_ENT=mm_lj; K_PRE=mm_lj; K_GEN=mm_lj_asm_gen.py; K_APRE=mm_lj_asm ;;
    ab) K_CSRC=mm_lj_kernel.c; K_ENT=mm_lj; K_PRE=ab_lj; K_GEN=mm_lj_asm_gen.py; K_APRE=ab_lj_asm
        # RC2N = nextafter((3*3.40)^2, +inf)
        K_DEFS="-DSIGMA_LJ=3.40 -DEPS_LJ=2.84e-3 -DRC2N=0x1.a028f5c28f5c3p+6 -DFULLVIR=1"
        K_GENOPT="--fullvir" ;;
    *) echo "unknown kind $1" >&2; exit 2 ;;
  esac
}
CXX="${CXX:-g++}"
CXXFLAGS="${CXXFLAGS:--std=c++20 -O3 -march=native}"

mkdir -p "${BIN_DIR}" "${KDIR}"

HAVE_MNCL=0
command -v mnclc >/dev/null 2>&1 && HAVE_MNCL=1
HAVE_LOADER=0
[[ -f /usr/include/gpfn3-loader.h && -f /usr/lib/libgpfn3-loader.a ]] && HAVE_LOADER=1
MNCL_FLAGS=""
[[ ${HAVE_MNCL} -eq 1 ]] && MNCL_FLAGS="$(pkg-config --cflags --libs mncl)"
LIBNUMA="$(ls /usr/lib/x86_64-linux-gnu/libnuma.so* 2>/dev/null | head -1 || true)"
ASM_LIBS="/usr/lib/libgpfn3-loader.a -lgpfn3 ${LIBNUMA:--lnuma} -lpthread"

build_mncl_kernels() {
  [[ ${HAVE_MNCL} -eq 1 ]] || { echo "  (skip MNCL kernels: mnclc なし)"; return 0; }
  local na np out kd csrc ent pre gen apre
  for kd in ${KINDS}; do
  kind_info "${kd}"; csrc=${K_CSRC}; ent=${K_ENT}; pre=${K_PRE}; gen=${K_GEN}; apre=${K_APRE}
  for na in ${NATOMS}; do
    for np in ${NPASSES}; do
      out="${KDIR}/${pre}_n${na}_p${np}.bin"
      if [[ -f "${out}" && "${out}" -nt "${SRC_DIR}/mncore2/${csrc}" ]]; then
        continue
      fi
      if [[ -f "${out}.log" && "${out}.log" -nt "${SRC_DIR}/mncore2/${csrc}" ]]; then
        continue  # 以前に失敗した版 (ログが残っている) は再試行しない
      fi
      echo "  mnclc  ${pre}_n${na}_p${np}.bin"
      # MNCL の DRAM 空間は 1 グループ 2^20 LW まで: 超える版は mnclc が失敗するのでスキップ
      if ! mnclc "${SRC_DIR}/mncore2/${csrc}" -e "${ent}" -o "${out}" \
        --cflags "-I${MNCL_INC} -DNATOM=${na} -DNPASS=${np} ${K_DEFS}" > "${out}.log" 2>&1; then
        echo "  (skip ${pre}_n${na}_p${np}: mnclc 失敗 — DRAM 容量超過の可能性, ${out}.log 参照)"
        rm -f "${out}"
        continue
      fi
      rm -f "${out}.log"
    done
  done
  done
}

build_asm_kernels() {
  command -v assemble3 >/dev/null 2>&1 || { echo "  (skip asm kernels: assemble3 なし)"; return 0; }
  local na np vsm maxp kd csrc ent pre gen apre
  for kd in ${KINDS}; do
  kind_info "${kd}"; csrc=${K_CSRC}; ent=${K_ENT}; pre=${K_PRE}; gen=${K_GEN}; apre=${K_APRE}
  for na in ${NATOMS}; do
    maxp="$(python3 "${SRC_DIR}/mncore2/${gen}" --natom "${na}" --max-npass ${K_GENOPT})"
    for np in $(seq 1 "${maxp}"); do
      vsm="${KDIR}/${apre}_n${na}_p${np}.vsm"
      if [[ -f "${KDIR}/${apre}_n${na}_p${np}.idma.dat" && \
            "${KDIR}/${apre}_n${na}_p${np}.idma.dat" -nt "${SRC_DIR}/mncore2/${gen}" ]]; then
        continue
      fi
      echo "  asmgen ${apre}_n${na}_p${np}"
      python3 "${SRC_DIR}/mncore2/${gen}" --natom "${na}" --npass "${np}" ${K_GENOPT} -o "${vsm}"
      assemble3 --loader --output-file "${KDIR}/${apre}_n${na}_p${np}" "${vsm}"
      # .idma.inst.txt (ステップ数) は実行時に必要なので残す
      rm -f "${KDIR}/${apre}_n${na}_p${np}".ddma.* "${KDIR}/${apre}_n${na}_p${np}".idma.inst
    done
  done
  done
}

build_host() {   # $1 = source, $2 = exe name, $3 = extra flags
  local src="$1" exe="$2" extra="${3:-}"
  if [[ ${HAVE_MNCL} -eq 1 ]]; then
    echo "  c++    ${exe}  (MNCL)"
    ${CXX} ${CXXFLAGS} ${extra} -DMNCORE2_USE_MNCL -I"${SRC_DIR}" "${SRC_DIR}/${src}" \
      -o "${BIN_DIR}/${exe}" ${MNCL_FLAGS} -lm
  fi
  if [[ ${HAVE_LOADER} -eq 1 ]]; then
    echo "  c++    ${exe}_asm  (assembly)"
    ${CXX} ${CXXFLAGS} ${extra} -DMNCORE2_USE_ASM -I"${SRC_DIR}" -I"${SRC_DIR}/mncore2/compat" \
      "${SRC_DIR}/${src}" -o "${BIN_DIR}/${exe}_asm" ${ASM_LIBS} -lm
  fi
  if [[ ${HAVE_MNCL} -eq 0 && ${HAVE_LOADER} -eq 0 ]]; then
    echo "ERROR: mnclc も gpfn3-loader も見つかりません" >&2
    exit 1
  fi
}

targets=("$@")
[[ ${#targets[@]} -eq 0 ]] && targets=(all)
for t in "${targets[@]}"; do
  case "$t" in
    kernels) build_mncl_kernels ;;
    asm) build_asm_kernels ;;
    core) build_host fuller_LJ_npt_md_core_mncore2.cpp fuller_LJ_core_mncore2 ;;
    core_omp) build_host fuller_LJ_npt_md_core_mncore2_omp.cpp fuller_LJ_core_mncore2_omp "-fopenmp" ;;
    full) build_host fuller_LJ_npt_md_mncore2.cpp fuller_LJ_mncore2 "-fopenmp" ;;
    mmmd) build_host fuller_LJ_npt_mmmd_mncore2.cpp fuller_mmmd_mncore2 "-fopenmp" ;;
    airebo) build_host fuller_airebo_npt_md_mncore2.cpp fuller_airebo_mncore2 "-fopenmp" ;;
    all)
      build_mncl_kernels
      [[ -f "${SRC_DIR}/mncore2/lj_force_asm_gen.py" ]] && build_asm_kernels
      for s in core core_omp full mmmd airebo; do
        case "$s" in
          core) f=fuller_LJ_npt_md_core_mncore2.cpp ;;
          core_omp) f=fuller_LJ_npt_md_core_mncore2_omp.cpp ;;
          full) f=fuller_LJ_npt_md_mncore2.cpp ;;
          mmmd) f=fuller_LJ_npt_mmmd_mncore2.cpp ;;
          airebo) f=fuller_airebo_npt_md_mncore2.cpp ;;
        esac
        [[ -f "${SRC_DIR}/${f}" ]] && bash "$0" "$s"
      done
      ;;
    *) echo "unknown target: $t" >&2; exit 2 ;;
  esac
done
echo "done."
