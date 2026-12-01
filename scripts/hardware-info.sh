#!/usr/bin/env bash
set -euo pipefail
nvidia-smi -q -d PCIE
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv
free -h
echo "memlock limit (KiB): $(ulimit -l)"
uname -a
