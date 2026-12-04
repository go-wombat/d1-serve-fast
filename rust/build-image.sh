#!/bin/sh
# Package the local Linux x86-64 release binary and its runtime dependencies.
set -eu
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="${CUDA_LIB:?Set CUDA_LIB to the CUDA 13 library directory}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sh package-runtime.sh "$tmp/rootfs"
cp Dockerfile.native "$tmp/Dockerfile"
docker build --provenance=false -t "${D1_IMAGE:-wombat/d1-serve-fast:current}" "$tmp"
