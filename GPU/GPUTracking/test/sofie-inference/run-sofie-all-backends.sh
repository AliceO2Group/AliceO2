#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODEL=${1:-${SCRIPT_DIR}/net.onnx}
if [[ ! -f $MODEL ]]; then
  echo "sofie-inference-test: model not found: $MODEL" >&2
  exit 2
fi

if [[ -n ${GPU_SYSTEM_ROOT:-} && -f $GPU_SYSTEM_ROOT/etc/gpu-features-available.sh ]]; then
  source "$GPU_SYSTEM_ROOT/etc/gpu-features-available.sh"
fi

has_cuda_device() {
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    return 0
  fi
  compgen -G "/proc/driver/nvidia/gpus/*" >/dev/null
}

has_rocm_device() {
  if command -v rocm-smi >/dev/null 2>&1 && rocm-smi -i >/dev/null 2>&1; then
    return 0
  fi
  [[ -e /dev/kfd ]] && compgen -G "/dev/dri/renderD*" >/dev/null
}

if [[ -n ${SOFIE_INFERENCE_TEST_BACKENDS:-} ]]; then
  IFS=', ' read -r -a BACKENDS <<< "$SOFIE_INFERENCE_TEST_BACKENDS"
  for BACKEND in "${BACKENDS[@]}"; do
    BACKEND=${BACKEND,,}
    if [[ $BACKEND == "cuda" ]] && ! has_cuda_device; then
      echo "sofie-inference-test: CUDA was requested but no CUDA device was detected" >&2
      exit 1
    fi
    if [[ $BACKEND == "hip" ]] && ! has_rocm_device; then
      echo "sofie-inference-test: HIP was requested but no ROCm device was detected" >&2
      exit 1
    fi
  done
else
  BACKENDS=()
  if [[ ${O2_GPU_CUDA_AVAILABLE:-0} == 1 ]]; then
    if has_cuda_device; then
      BACKENDS+=(cuda)
    else
      echo "sofie-inference-test: CUDA is available but no CUDA device was detected" >&2
      exit 1
    fi
  fi
  if [[ ${O2_GPU_ROCM_AVAILABLE:-0} == 1 ]]; then
    if has_rocm_device; then
      BACKENDS+=(hip)
    else
      echo "sofie-inference-test: ROCm is available but no ROCm device was detected" >&2
      exit 1
    fi
  fi
  if [[ ${#BACKENDS[@]} == 0 ]]; then
    echo "sofie-inference-test: no GPU backend available, skipping"
    exit 0
  fi
fi

echo "sofie-inference-test: selected backends: ${BACKENDS[*]}"

FAILURES=()
for BACKEND in "${BACKENDS[@]}"; do
  [[ -n $BACKEND ]] || continue
  BACKEND=${BACKEND,,}
  echo "sofie-inference-test: running ${BACKEND}"
  if ! "${SCRIPT_DIR}/run-sofie-${BACKEND}.sh" "$MODEL"; then
    FAILURES+=("$BACKEND")
  fi
done

if [[ ${#FAILURES[@]} != 0 ]]; then
  echo "sofie-inference-test: failed backends: ${FAILURES[*]}" >&2
  exit 1
fi

echo "sofie-inference-test: all backends passed"
