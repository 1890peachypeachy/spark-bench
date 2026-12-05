#!/usr/bin/env python3
"""Per-node Kimi K3.1-Pro EXLR8 slice downloader.
Usage: python3 runner.py <list.json> <dest_dir> <marker_dir> <tag>
Downloads each file with hf_hub_download, revision-pinned, 6 threads, 6 tries/file.
Writes .HALF_DONE_<tag> (zero failures + all sizes match) or .HALF_FAIL_<tag> in marker_dir.
"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

REPO = 'kindlingai/Kimi-K3.1-Pro-exlr8-k1p5'
REV = '84b2e312cd722750104c1730ec89d468ef56760b'

os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '600')
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '120')
# 2026-12-05: this repo wedges per-protocol under Xet (zero-byte .incomplete shards,
# fast plain-HTTPS range probes). Fixed per fleet skill: force classic HTTP path.
os.environ['HF_HUB_DISABLE_XET'] = '1'

list_path, dest, marker_dir, tag = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
files = json.load(open(list_path))
os.makedirs(dest, exist_ok=True)
os.makedirs(marker_dir, exist_ok=True)

from huggingface_hub import hf_hub_download

log = open(os.path.join(marker_dir, 'runner.log'), 'a')
def emit(s):
    log.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {s}\n"); log.flush()

emit(f"START {tag}: {len(files)} files, {sum(f['size'] for f in files)/1e9:.1f} GB -> {dest}")

def dl(f):
    for attempt in range(6):
        try:
            hf_hub_download(REPO, f['name'], revision=REV, local_dir=dest)
            emit(f"OK {f['name']}")
            return None
        except Exception as e:
            emit(f"RETRY{attempt} {f['name']}: {str(e)[:120]}")
            time.sleep(min(10 * (attempt + 1), 60))
    return f['name']

fails = []
with ThreadPoolExecutor(6) as ex:
    for r in ex.map(dl, files):
        if r:
            fails.append(r)

bad = []
for f in files:
    p = os.path.join(dest, f['name'])
    try:
        if os.path.getsize(p) != f['size']:
            bad.append(f['name'])
    except OSError:
        if f['name'] not in fails:
            bad.append(f['name'])

if fails or bad:
    open(os.path.join(marker_dir, f'.HALF_FAIL_{tag}'), 'w').write(
        json.dumps({'fails': fails, 'bad_sizes': bad}))
    emit(f"FAIL {tag}: {len(fails)} dl failures, {len(bad)} size mismatches")
    sys.exit(1)
open(os.path.join(marker_dir, f'.HALF_DONE_{tag}'), 'w').write('ok\n')
emit(f"HALF_DONE {tag}: {len(files)} files, all sizes match")
