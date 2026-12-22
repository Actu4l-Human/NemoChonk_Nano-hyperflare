#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
exec python3.12 -EBs tools/launch.py prepare "$@"
