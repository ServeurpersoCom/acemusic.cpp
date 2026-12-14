#!/bin/bash

set -eo pipefail

for backend in CUDA0 Vulkan0 CPU; do
    ./test-stages.py --device $backend 2>&1 | tee ${backend}-stages.log
done
