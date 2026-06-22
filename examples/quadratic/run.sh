#!/usr/bin/env bash
# The fixed run command (set once on the baseline; identical on every node).
set -euo pipefail
python3 train.py
