#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SYSROOT="$ROOT/build/linux-sysroot"
IMAGE_NAME="gpucc-x86-64-env:latest"
BASE_IMAGE="gcc:13-bookworm"

echo "==> Ensuring Docker image $IMAGE_NAME (platform linux/amd64)..."
if ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
    docker pull --platform linux/amd64 "$BASE_IMAGE"
    docker tag "$BASE_IMAGE" "$IMAGE_NAME"
fi

echo "==> Extracting x86-64 Linux sysroot headers to $SYSROOT..."
rm -rf "$SYSROOT"
mkdir -p "$SYSROOT/usr"

CID=$(docker create --platform linux/amd64 "$IMAGE_NAME" /bin/true)
trap 'docker rm "$CID" >/dev/null 2>&1 || true' EXIT

docker cp "$CID:/usr/include" "$SYSROOT/usr/include"

# Also copy GCC builtin headers (stddef.h, stdarg.h, etc.) if present
GCC_INC=$(docker run --rm --platform linux/amd64 "$IMAGE_NAME" gcc -print-file-name=include)
if [ -n "$GCC_INC" ] && [ "$GCC_INC" != "include" ]; then
    mkdir -p "$SYSROOT/usr/lib/gcc-include"
    docker cp "$CID:$GCC_INC/." "$SYSROOT/usr/lib/gcc-include/"
fi

# Verify key headers exist
test -f "$SYSROOT/usr/include/stdio.h"
test -d "$SYSROOT/usr/include/x86_64-linux-gnu"
echo "==> Sysroot ready at $SYSROOT"
ls -la "$SYSROOT/usr/include/stdio.h"
