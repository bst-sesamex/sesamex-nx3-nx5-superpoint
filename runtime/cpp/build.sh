#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-c1200}"
case "${TARGET}" in
  a1000|A1000|a1000b|A1000B|-a1000|-A1000)
    DEVICE="A1000B"
    SUFFIX="a1000"
    SDK_DEFAULT="/opt/bstos/a1000b-jammy-arm64-sdk"
    ;;
  c1200|C1200|-c1200|-C1200)
    DEVICE="C1200"
    SUFFIX="c1200"
    SDK_DEFAULT="/opt/bstos/c1200-jammy-arm64-sdk"
    ;;
  *)
    echo "Usage: $0 [c1200|a1000]" >&2
    exit 1
    ;;
esac

BUILD_DIR="${SCRIPT_DIR}/build-${SUFFIX}"
SDK_ROOT="${BST_SDK_ROOT:-${SDK_DEFAULT}}"

if [[ -z "${SDKTARGETSYSROOT:-}" && -f "${SDK_ROOT}/environment-setup-sdk" ]]; then
  set +euo pipefail
  # shellcheck disable=SC1091
  source "${SDK_ROOT}/environment-setup-sdk"
  set -euo pipefail
fi

rm -rf "${BUILD_DIR}"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DDEVICE="${DEVICE}"
cmake --build "${BUILD_DIR}" --target superpoint -j"$(nproc 2>/dev/null || echo 4)"

echo "Built: ${BUILD_DIR}/superpoint -> ${SCRIPT_DIR}/../prebuild/superpoint-${SUFFIX}"
