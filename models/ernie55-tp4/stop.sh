#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "${1:-$HERE/env.conf}"
for h in "${HOSTS[@]}"; do
  ssh -o BatchMode=yes "$h" "docker rm -f ${CTN} >/dev/null 2>&1 || true" &
done
wait
echo "Stopped ${CTN} on ${HOSTS[*]}"
