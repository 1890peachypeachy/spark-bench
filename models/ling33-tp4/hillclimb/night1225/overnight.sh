#!/bin/bash
set -eu
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin:$HOME/.bun/bin"
cd "$HOME/recipe-db/spark-bench/models/ling33-tp4/hillclimb/night1225"
exec >>night.log 2>&1
date
restore(){
 trap - EXIT
 date
 echo RESTORING
 for i in 1 2 3; do
 ssh spark3 'cd ~/ling33; flock -n lock true' && break
 sleep 30
 done
 ssh spark3 'cd ~/ling33; flock -n lock true' || exit 3
 spark-lane down ling33-tp4 || exit 4
 sleep 15
 spark-lane up dsv41-1214 || exit 5
 spark-lane verify dsv41-1214 && ssh spark3 'docker ps --format "{{.Names}} {{.Image}}"|grep spark-ds41f' && echo DEEPSEEK_VERIFIED
 date
}
ssh spark3 'cd ~/ling33; test ! -e STOP && flock -n lock true && test "$(docker inspect -f "{{.Config.Labels.arm}}" ling33-tp4)" = control33 && systemctl --user stop ling33-alias'
trap restore EXIT
ssh spark3 'cd ~/ling33; timeout 10000 bash run_arms.sh dg262 net262' 
echo ROUND1_COMPLETE
for i in {1..60}; do [ -f second.ready ] && break; sleep 30; done
if [ -f second.ready ]; then
 bash second.ready
else
 ssh spark3 'cd ~/ling33; timeout 6000 bash run_arms.sh dgnet262'
fi
echo ROUND2_COMPLETE
