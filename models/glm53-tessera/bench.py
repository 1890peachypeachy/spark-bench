#!/usr/bin/env python3
"""Streaming decode bench: C1 code/prose/json + C2/C4 aggregate. Usage: bench.py <base_url> [label]"""
import json, sys, time, threading, urllib.request
URL = sys.argv[1].rstrip('/') + '/chat/completions'
LABEL = sys.argv[2] if len(sys.argv) > 2 else ''
P = {
 'code': 'Write a complete Python implementation of an AVL tree with insert, delete and in-order traversal. Code only.',
 'prose': 'Write a 500-word essay on why the Roman Republic fell.',
 'json': 'Output a JSON array of 30 objects, each with fields id, name, email, city, age. Only JSON.',
}
def run(prompt, n=700, out=None):
    body = json.dumps({'model': 'GLM-5.3-Flash-EXL3', 'max_tokens': n, 'stream': True, 'temperature': 0,
        'chat_template_kwargs': {'enable_thinking': False}, 'thinking': {'type': 'disabled'},
        'stream_options': {'include_usage': True}, 'messages': [{'role': 'user', 'content': prompt}]}).encode()
    t0 = time.time(); first = None; toks = 0
    with urllib.request.urlopen(urllib.request.Request(URL, body, {'content-type': 'application/json'}), timeout=600) as r:
        for line in r:
            if not line.startswith(b'data: ') or line.strip() == b'data: [DONE]': continue
            d = json.loads(line[6:])
            if d.get('usage'): toks = d['usage']['completion_tokens']
            for c in d.get('choices', []):
                dl = c.get('delta', {})
                if (dl.get('content') or dl.get('reasoning_content')) and first is None: first = time.time()
    t1 = time.time()
    res = dict(ttft=round(first - t0, 2), toks=toks, dec=round((toks - 1) / (t1 - first), 1))
    if out is not None: out.append(res)
    return res
run('hi', 8)  # warm
for k, p in P.items(): print(LABEL, 'C1', k, run(p), flush=True)
for c in (2, 4, 8):
    out = []; ts = [threading.Thread(target=run, args=(P['code'], 500, out)) for _ in range(c)]
    t0 = time.time(); [t.start() for t in ts]; [t.join() for t in ts]
    print(LABEL, f'C{c} aggregate', round(sum(o['toks'] for o in out) / (time.time() - t0), 1), 'tok/s', flush=True)
