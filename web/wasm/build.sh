#!/bin/sh
# Builds src/sampler.wasm. Requires clang and wasm-ld with the wasm32 target (no Emscripten or libc).
set -eu
cd "$(dirname "$0")"
"${CC:-clang}" --target=wasm32 -O3 -nostdlib -ffp-contract=off \
  -Wl,--no-entry -Wl,--export-memory -Wl,--export=__heap_base \
  -Wl,--initial-memory=131072 -Wl,--max-memory=268435456 \
  sampler.c -o ../src/sampler.wasm
