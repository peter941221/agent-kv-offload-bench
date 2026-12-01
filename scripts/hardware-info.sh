#!/usr/bin/env bash
set -euo pipefail
# The detailed `-q -d PCIE` option is unavailable in some WSL drivers.
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,power.limit,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
free -h
echo "memlock limit (KiB): $(ulimit -l)"
uname -a
