#!/bin/bash
set -eu
cd "$(dirname "$0")"
if mkdir .started 2>/dev/null; then
 exec /bin/bash campaign.sh
fi
exec /bin/launchctl remove com.spark.lingnight1225
