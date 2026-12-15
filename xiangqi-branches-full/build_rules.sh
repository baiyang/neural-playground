#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
compiler=( "${CXX:-clang++}" --target=wasm32 )
if [[ -n ${ZIG:-} ]]; then compiler=( "$ZIG" c++ -target wasm32-freestanding ); fi
"${compiler[@]}" -O3 -ffreestanding -fno-exceptions -fno-rtti -nostdlib -Wl,--no-entry -Wl,--export=board_ptr -Wl,--export=moves_ptr -Wl,--export=legal_moves -Wl,--export=in_check -Wl,--export-memory rules.cpp rules_buffers.cpp -o rules.wasm
