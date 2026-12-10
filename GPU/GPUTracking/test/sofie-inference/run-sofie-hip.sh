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

ROCM_HOME=${O2_GPU_ROCM_HOME:-/opt/rocm}
export LD_LIBRARY_PATH="$ROCM_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
DEVICE_ID=${SOFIE_INFERENCE_TEST_DEVICE_ID:-0}

# The model has to be compiled for the architecture of the GPU that runs it: prefer the installed device over the architecture O2 was built for
ARCH=${SOFIE_INFERENCE_TEST_ARCH:-}
if [[ -z $ARCH ]] && command -v rocminfo >/dev/null 2>&1; then
  ARCH=$(rocminfo 2>/dev/null | grep -o -E 'gfx[0-9a-f]+' | sed -n "$((DEVICE_ID + 1))p" || true)
  [[ -n $ARCH ]] || ARCH=$(rocminfo 2>/dev/null | grep -o -E 'gfx[0-9a-f]+' | head -n 1 || true)
fi
ARCH=${ARCH:-${O2_GPU_ROCM_AVAILABLE_ARCH%%[;,]*}}
if [[ -z $ARCH ]]; then
  echo "sofie-inference-test: could not determine the GPU architecture, set SOFIE_INFERENCE_TEST_ARCH (e.g. gfx908)" >&2
  exit 1
fi

COMPILER=${SOFIE_INFERENCE_TEST_COMPILER:-$ROCM_HOME/bin/hipcc}
echo "sofie-inference-test: hip, architecture $ARCH, compiler $COMPILER"

exec "$TESTER" \
  --model "$MODEL" \
  --backend hip \
  --architecture "$ARCH" \
  --compiler "$COMPILER" \
  --device-id "$DEVICE_ID" \
  --expected-input-elements "${SOFIE_INFERENCE_TEST_EXPECTED_INPUTS:-246}" \
  --expected-output-elements "${SOFIE_INFERENCE_TEST_EXPECTED_OUTPUTS:-7}"
