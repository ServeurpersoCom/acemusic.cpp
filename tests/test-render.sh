#!/bin/bash

set -eo pipefail

for backend in CUDA0 Vulkan0 CPU; do
    ./test-render.py --device $backend 2>&1 | tee ${backend}-render.log
done
