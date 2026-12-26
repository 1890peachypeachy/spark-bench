set -euo pipefail
cd ~/ling33/day26
for i in {1..480}; do grep -q FETCH_DONE fetch.log && break; sleep 5;done
grep -q FETCH_DONE fetch.log
python3 widths.py
python3 verify.py
python3 prepare.py
bash -n run26.sh
for a in ../kit/exp/d26*.env;do
 (set -eu; here=$(realpath ../kit); ENVS=(); MOUNTS=(); VARGS=(); source "$a"; test "$CTX" = 262144; echo "$a" "$SEQS" "$BATCH"; for m in "${MOUNTS[@]}";do test -s "${m%%:*}";done)
done
for h in spark@10.73.0.1 spark2@10.73.0.2 spark4@10.73.0.4;do
 ssh -n -o ConnectTimeout=6 "$h" 'test -s /var/tmp/models/Ling-3.3-flash-dspark-7516999/VERIFIED && test -s /var/tmp/models/Ling-3.3-flash-dspark-7516999/draft_model.safetensors && docker inspect ling33-tp4 -f "{{.Config.Labels.arm}}"|grep -qx orig5b12x'
done
echo STAGED
exec bash campaign26.sh
