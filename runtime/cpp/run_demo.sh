#!/bin/sh
set -e

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"

detect_platform() {
    if [ -n "${BST_PLATFORM:-}" ]; then
        echo "$BST_PLATFORM" | tr '[:upper:]' '[:lower:]'
        return
    fi
    _info=""
    for _f in /proc/device-tree/compatible /proc/device-tree/model /etc/os-release; do
        [ -r "$_f" ] && _info="$_info $(tr '\000' ' ' < "$_f" 2>/dev/null || true)"
    done
    _info="$_info $(uname -a 2>/dev/null || true)"
    case "$(printf '%s' "$_info" | tr '[:upper:]' '[:lower:]')" in
        *a1000*) echo "a1000" ;;
        *)       echo "c1200" ;;
    esac
}

PLATFORM=""
if [ "${1:-}" = "a1000" ] || [ "${1:-}" = "-A1000" ] || [ "${1:-}" = "-a1000" ]; then
    PLATFORM="a1000"; shift
elif [ "${1:-}" = "c1200" ] || [ "${1:-}" = "-C1200" ] || [ "${1:-}" = "-c1200" ]; then
    PLATFORM="c1200"; shift
else
    PLATFORM=$(detect_platform)
fi

BIN=""
for cand in \
    "$SCRIPT_DIR/../prebuild/superpoint-$PLATFORM" \
    "$SCRIPT_DIR/superpoint-$PLATFORM" \
    "$SCRIPT_DIR/build-$PLATFORM/superpoint"; do
    if [ -x "$cand" ]; then
        BIN="$cand"
        break
    fi
done
if [ -z "$BIN" ]; then
    echo "superpoint-$PLATFORM binary not found. Run ./build.sh $PLATFORM in SDK container first." >&2
    exit 1
fi

MODEL_DIR="$SCRIPT_DIR/../../model/$PLATFORM/superpoint-$PLATFORM"
IMG0="$SCRIPT_DIR/../../test_data/image0.png"
IMG1="$SCRIPT_DIR/../../test_data/image1.png"
mkdir -p "$SCRIPT_DIR/output"

echo "============== Running SuperPoint ($PLATFORM) =============="
if [ -f "$IMG1" ]; then
    "$BIN" -i "$IMG0" -i2 "$IMG1" -m "$MODEL_DIR" -o "$SCRIPT_DIR/output/superpoint_matches.jpg" -w 5 -n 50 "$@"
else
    "$BIN" -i "$IMG0" -m "$MODEL_DIR" -o "$SCRIPT_DIR/output/superpoint_kpts.jpg" -w 5 -n 50 "$@"
fi
