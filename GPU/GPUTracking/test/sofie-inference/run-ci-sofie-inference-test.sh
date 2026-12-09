#!/usr/bin/env bash
set -euo pipefail

# CI entry point for the SOFIE GPU inference test.
#
# This is meant to be called from an alidist recipe (O2-GPU-test) that has the
# O2 dependency environment loaded (SOFIE, gpu-system). It derives the GPU
# backends to test the same way the other O2 GPU CI recipes do (O2GPUCI_BACKENDS
# or gpu-features-available.sh), and fails if no GPU backend ends up being
# tested: a GPU CI check that silently tests nothing is not a GPU CI check.
#
# usage: run-ci-sofie-inference-test.sh
#   Runs the executable and model installed alongside this script.
#
# Environment:
#   O2GPUCI_BACKENDS   Comma/space separated list of backends to require
#                      (CUDA, HIP). Defaults to what gpu-system detected.
#   SOFIE_INFERENCE_TEST_BINARY      Optional test executable override.
#   SOFIE_INFERENCE_TEST_DEVICE_ID   GPU device id, defaults to 0.
#   SOFIE_INFERENCE_TEST_ARCH        GPU architecture (e.g. sm_80, gfx908), defaults to the installed device.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export SOFIE_INFERENCE_TEST_BINARY=${SOFIE_INFERENCE_TEST_BINARY:-$SCRIPT_DIR/o2-test-gpu-sofie-inference}

if [[ -n ${GPU_SYSTEM_ROOT:-} && -f $GPU_SYSTEM_ROOT/etc/gpu-features-available.sh ]]; then
  source "$GPU_SYSTEM_ROOT/etc/gpu-features-available.sh"
fi

GPU_BACKENDS=()
if [[ -n ${O2GPUCI_BACKENDS:-} ]]; then
  read -r -a GPU_BACKENDS <<< "${O2GPUCI_BACKENDS//,/ }"
else
  [[ ${O2_GPU_CUDA_AVAILABLE:-0} == 1 ]] && GPU_BACKENDS+=(CUDA)
  [[ ${O2_GPU_ROCM_AVAILABLE:-0} == 1 ]] && GPU_BACKENDS+=(HIP)
fi

if [[ ${#GPU_BACKENDS[@]} == 0 ]]; then
  echo "sofie-inference-ci: no GPU backend selected or detected." >&2
  echo "Set O2GPUCI_BACKENDS='CUDA,HIP' in CI to require both production GPU backends." >&2
  exit 1
fi

BACKENDS=()
for BACKEND in "${GPU_BACKENDS[@]}"; do
  case "${BACKEND^^}" in
    CUDA) BACKENDS+=(cuda) ;;
    HIP | ROCM) BACKENDS+=(hip) ;;
    *)
      echo "sofie-inference-ci: unsupported backend requested: $BACKEND" >&2
      exit 1
      ;;
  esac
done

export SOFIE_INFERENCE_TEST_BACKENDS=$(
  IFS=,
  echo "${BACKENDS[*]}"
)
echo "sofie-inference-ci: backends: $SOFIE_INFERENCE_TEST_BACKENDS"

exec "$SCRIPT_DIR/run-sofie-all-backends.sh" "$SCRIPT_DIR/net.onnx"
