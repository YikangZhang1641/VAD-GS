#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for dir in cuda/edge cuda/riskdraw; do
  (cd "$dir" && python setup.py build_ext --inplace)
done
