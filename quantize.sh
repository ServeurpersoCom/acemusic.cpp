#!/bin/bash

set -eu

Q="./build/quantize"

quantize() {
    local native="$1" type="$2"
    local out="${native%-*.gguf}-${type}.gguf"
    if [ -f "$out" ]; then
        echo "[Skip] $out"
    else
        $Q "$native" "$out" "$type"
    fi
}

# Language model 2B and DiT 2.9B (native BF16): no Q4_K_M, a music code LM
# drifts below Q5
for type in Q5_K_M Q6_K Q8_0; do
    quantize models/ACE-Music-V1-Flash-lm-BF16.gguf "$type"
    quantize models/ACE-Music-V1-Flash-dit-BF16.gguf "$type"
done

# Audio encoder 632M and transcriber head 57M (native F32): Q8_0 alone, the
# quant the head and its encoder share; the linear projections alone, the
# convolutions, tables, positions and LoRA factors kept exact
quantize models/MERT-v2-FullSong-F32.gguf Q8_0
quantize models/SheetSage2-F32.gguf Q8_0

# Audio decoder: never quantized, its weights carry the audio and stay native F32
