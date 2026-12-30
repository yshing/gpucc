#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE_NAME="gpucc-x86-64-env:latest"
exec docker run --rm -i --platform linux/amd64 \
    -v "$ROOT:$ROOT" \
    -v /tmp:/tmp \
    -w "$PWD" \
    "$IMAGE_NAME" gcc "$@"
