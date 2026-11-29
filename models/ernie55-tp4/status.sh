#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "${1:-$HERE/env.conf}"
for h in "${HOSTS[@]}"; do
  ssh -o BatchMode=yes "$h" "printf '%-10s %-35s avail=%sG\n' \$(hostname) \"\$(docker ps -a --filter name=^/${CTN}$ --format '{{.Status}}')\" \$(free -g | awk 'NR==2{print \$7}')"
done
ssh -o BatchMode=yes "${HOSTS[0]}" "curl -s -m 3 -o /dev/null -w 'health http=%{http_code}\n' http://127.0.0.1:${PORT}/health || true"
