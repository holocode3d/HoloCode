#!/usr/bin/env bash
# Shared driver discovery for Triton (used by the fla kernels). Triton takes the
# libcuda.so.1 locations from the ldconfig cache and fails with "libcuda.so cannot
# found!" when none of them exists, e.g. when the cache points at a stale
# /usr/local/cuda/compat/lib while the driver is mounted in /usr/local/nvidia/lib64.
# If no cached location exists, export TRITON_LIBCUDA_PATH to the first directory
# that has libcuda.so.1. An explicit user setting is always respected.
if [ -z "${TRITON_LIBCUDA_PATH:-}" ]; then
  _holo_cached_ok=0
  while read -r _holo_lib; do
    if [ -e "${_holo_lib}" ]; then
      _holo_cached_ok=1
      break
    fi
  done < <(ldconfig -p 2>/dev/null | awk '/libcuda\.so\.1 /{print $NF}')
  if [ "${_holo_cached_ok}" -eq 0 ]; then
    for _holo_dir in /usr/local/nvidia/lib64 /usr/lib/x86_64-linux-gnu /usr/lib64 \
      /usr/local/cuda/compat/lib /usr/local/cuda/compat; do
      if [ -e "${_holo_dir}/libcuda.so.1" ]; then
        export TRITON_LIBCUDA_PATH="${_holo_dir}"
        break
      fi
    done
  fi
  unset _holo_cached_ok _holo_lib _holo_dir
fi
