#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODEL=${1:-${SCRIPT_DIR}/net.onnx}
if [[ ! -f $MODEL ]]; then
  echo "sofie-inference-test: model not found: $MODEL" >&2
  exit 2
fi

TESTER=${SOFIE_INFERENCE_TEST_BINARY:-${SCRIPT_DIR}/o2-test-gpu-sofie-inference}

if [[ -n ${GPU_SYSTEM_ROOT:-} && -f $GPU_SYSTEM_ROOT/etc/gpu-features-available.sh ]]; then
  source "$GPU_SYSTEM_ROOT/etc/gpu-features-available.sh"
fi

CUDA_HOME_DIR=${O2_GPU_CUDA_HOME:-/usr/local/cuda}
DEVICE_ID=${SOFIE_INFERENCE_TEST_DEVICE_ID:-0}

add_library_path() {
  [[ -d $1 ]] && export LD_LIBRARY_PATH="$1${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  return 0
}
add_library_path "$CUDA_HOME_DIR/lib64"
add_library_path "$CUDA_HOME_DIR/targets/x86_64-linux/lib"
for DRIVER_DIR in /usr/lib64 /usr/lib/x86_64-linux-gnu /usr/lib/wsl/lib /usr/local/nvidia/lib64; do
  if [[ -e $DRIVER_DIR/libcuda.so.1 || -e $DRIVER_DIR/libcuda.so ]]; then
    add_library_path "$DRIVER_DIR"
    break
  fi
done

# The model has to be compiled for the architecture of the GPU that runs it
ARCH=${SOFIE_INFERENCE_TEST_ARCH:-}
if [[ -z $ARCH ]] && command -v nvidia-smi >/dev/null 2>&1; then
  CAPABILITY=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$DEVICE_ID" 2>/dev/null | head -n 1 | tr -d '. ' || true)
  [[ -n $CAPABILITY ]] && ARCH=sm_$CAPABILITY
fi
if [[ -z $ARCH && -n ${O2_GPU_CUDA_AVAILABLE_ARCH:-} ]]; then
  ARCH=sm_$(echo "${O2_GPU_CUDA_AVAILABLE_ARCH%%[;,]*}" | grep -o -E '^[0-9]+')
fi
if [[ -z $ARCH ]]; then
  echo "sofie-inference-test: could not determine the GPU architecture, set SOFIE_INFERENCE_TEST_ARCH (e.g. sm_80)" >&2
  exit 1
fi

COMPILER=${SOFIE_INFERENCE_TEST_COMPILER:-$CUDA_HOME_DIR/bin/nvcc}
[[ -x $COMPILER ]] || COMPILER=$(command -v nvcc || echo "$COMPILER")
echo "sofie-inference-test: cuda, architecture $ARCH, compiler $COMPILER"

exec "$TESTER" \
  --model "$MODEL" \
  --backend cuda \
  --architecture "$ARCH" \
  --compiler "$COMPILER" \
  --device-id "$DEVICE_ID" \
  --expected-input-elements "${SOFIE_INFERENCE_TEST_EXPECTED_INPUTS:-246}" \
  --expected-output-elements "${SOFIE_INFERENCE_TEST_EXPECTED_OUTPUTS:-7}"
