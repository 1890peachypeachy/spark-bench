#!/bin/bash
# spark3, lane DOWN. gr8 v1.2.0 (ab2eb95f) + attic f5e0bdc4 + GR8_FABRIC_TC rebased (b33d4a99)
# stage 1: engine image; stage 2: recipe thin layer (recipe at 4a75c65 = v3.3)
cd /var/tmp/gr8-build/src-v120-tc || exit 1
LOG=/var/tmp/gr8-build/build-v120-tc.log
echo "$(date +%T) build start (GR8_WIDTHS=4)" > $LOG
docker build --progress=plain --build-arg GR8_WIDTHS=4 -t gr8:v120-attic-tc-base . >> $LOG 2>&1; rc=$?
echo "$(date +%T) base build exit=$rc" >> $LOG
[ $rc = 0 ] || { echo BUILD_FAIL >> $LOG; exit 1; }
cd /var/tmp/gr8/recipe && docker build --build-arg GR8_IMAGE=gr8:v120-attic-tc-base -t gr8:v120-attic-tc . >> $LOG 2>&1; rc=$?
echo "$(date +%T) thin build exit=$rc" >> $LOG
[ $rc = 0 ] && echo BUILD_OK >> $LOG || echo BUILD_FAIL >> $LOG
