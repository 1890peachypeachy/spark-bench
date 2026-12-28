#!/usr/bin/env python3
"""Runs on the Ling head. Stop the alias at the first reading with nothing running or waiting, or after `limit` seconds."""
import json
import subprocess
import time
import urllib.request

LIMIT = 300
t0 = time.time()
while True:
    try:
        text = urllib.request.urlopen("http://127.0.0.1:8899/metrics", timeout=5).read().decode()
        n = sum(float(line.rsplit(" ", 1)[1]) for line in text.splitlines()
                if line.startswith(("vllm:num_requests_running{", "vllm:num_requests_waiting{")))
    except OSError:
        n = None
    if n == 0 or time.time() - t0 >= LIMIT:
        break
    time.sleep(0.5)
subprocess.run(["systemctl", "--user", "stop", "ling33-alias.service"], check=True, timeout=120)
print(json.dumps({"case": "first zero reading" if n == 0 else "no zero reading before the limit", "in_flight_at_stop": n, "waited_s": round(time.time() - t0, 1)}))
