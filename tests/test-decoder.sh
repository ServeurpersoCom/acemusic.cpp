#!/bin/bash

set -eo pipefail

for backend in CUDA0 Vulkan0 CPU; do
    ./test-decoder.py --device $backend 2>&1 | tee ${backend}-decoder.log
done
