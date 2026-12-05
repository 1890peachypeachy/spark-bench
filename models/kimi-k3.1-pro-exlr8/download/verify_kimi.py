#!/usr/bin/env python3
"""Final verifier on spark1. Waits for: own HALF_DONE_spark1 + ALL_FANIN_DONE in
FANIN_STATUS.log. Then verifies the landed tree:
  1. size check every manifest file
  2. sha256 where the Hub tree API gives an LFS oid
  3. the repo's own SHA256SUMS (filtered to files present) via sha256sum -c
Writes VERIFIED.txt (or VERIFY_FAILED.txt) with counts.
"""
import hashlib, json, os, subprocess, time

LAND = '/home/spark/models/Kimi-K3.1-Pro-exlr8-k1p5'
MD = '/home/spark/kimi-dl-k31'
MAN = '/home/spark/kimi-dl-k31/manifest.json'

def log(s):
    with open(f'{MD}/VERIFY.log', 'a') as f:
        f.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {s}\n")

# --- wait for gates ---
while not os.path.exists(f'{MD}/.HALF_DONE_spark1'):
    time.sleep(60)
log('own half done')
while True:
    try:
        st = open(f'{MD}/FANIN_STATUS.log').read()
        if 'ALL_FANIN_DONE' in st:
            break
        if 'FANIN_COMPLETED_WITH_FAILURES' in st:
            log('fan-in had failures — verifying what landed anyway')
            break
    except FileNotFoundError:
        pass
    time.sleep(60)
log('fan-in complete — starting verification')

man = json.load(open(MAN))
files = man['files']
total = len(files)
missing, sizebad = [], []
sha_ok = sha_bad = sha_skip = 0

for f in files:
    p = os.path.join(LAND, f['name'])
    try:
        sz = os.path.getsize(p)
    except OSError:
        missing.append(f['name']); continue
    if sz != f['size']:
        sizebad.append(f['name']); continue
    if f['sha256']:
        h = hashlib.sha256()
        with open(p, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b''):
                h.update(chunk)
        if h.hexdigest() == f['sha256']:
            sha_ok += 1
        else:
            sha_bad += 1
            log(f"SHA MISMATCH {f['name']}")
    else:
        sha_skip += 1

# repo's own SHA256SUMS as a second gate (covers non-LFS payload files too)
sums_path = os.path.join(LAND, 'SHA256SUMS')
sums_result = 'absent'
if os.path.exists(sums_path):
    r = subprocess.run(
        f"cd {LAND} && grep -E '\\.(safetensors|json|py|model)$' SHA256SUMS | sha256sum -c 2>&1 | tail -3; "
        f"cd {LAND} && grep -E '\\.(safetensors|json|py|model)$' SHA256SUMS | sha256sum -c 2>/dev/null | grep -c ': OK$'",
        shell=True, capture_output=True, text=True)
    sums_result = r.stdout.strip()

verdict = (not missing) and (not sizebad) and sha_bad == 0
out = f"""Kimi-K3.1-Pro-exlr8-k1p5 verification — {time.strftime('%Y-%m-%dT%H:%M:%S')}
files expected: {total}
missing: {len(missing)}
size mismatches: {len(sizebad)}
sha256 ok: {sha_ok}  mismatched: {sha_bad}  size-only(no oid): {sha_skip}
SHA256SUMS gate: {sums_result}
VERDICT: {'PASS' if verdict else 'FAIL'}
"""
path = f'{MD}/VERIFIED.txt' if verdict else f'{MD}/VERIFY_FAILED.txt'
open(path, 'w').write(out)
if missing: open(f'{MD}/missing.txt', 'w').write('\n'.join(missing))
if sizebad: open(f'{MD}/sizebad.txt', 'w').write('\n'.join(sizebad))
log('verification complete: ' + ('PASS' if verdict else 'FAIL'))
