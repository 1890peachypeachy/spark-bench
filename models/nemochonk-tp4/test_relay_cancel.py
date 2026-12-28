#!/usr/bin/env python3
"""test_relay_cancel.py relay.py  (stand-in model server; checks that abandoned requests cost the model nothing)"""
import json, os, socket, subprocess, sys, threading, time

seen, ended = [], {}


def serve(c):
    head = c.recv(65536).decode("latin1")
    if head.startswith("GET /v1/models"):
        b = json.dumps({"data": [{"id": "NemoChonk-test"}]}).encode()
        c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % len(b) + b)
        return c.close()
    name = next(n for n in ("first", "leaver", "patient", "stream") if n in head)
    seen.append(name)
    if name == "patient":
        b = b'{"choices":[{"message":{"content":"ok"}}]}'
        c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(b) + b)
        return c.close()
    if name == "stream":
        c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: 1\n\n")
    c.settimeout(20)
    try:
        ended[name] = (c.recv(1) == b"", time.time())
    except socket.timeout:
        ended[name] = (False, time.time())


s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", 18997))
s.listen(20)


def accept():
    while True:
        threading.Thread(target=serve, args=(s.accept()[0],), daemon=True).start()


threading.Thread(target=accept, daemon=True).start()
p = subprocess.Popen([sys.executable, sys.argv[1]], stdout=subprocess.PIPE, text=True,
                     env=dict(os.environ, RELAY_BIND="127.0.0.1:18996", RELAY_UPSTREAMS="127.0.0.1:18997", RELAY_SLOTS="1"))
time.sleep(1)


def send(name, stream=False):
    d = json.dumps({"messages": [{"role": "user", "content": name}], "stream": stream}).encode()
    k = socket.create_connection(("127.0.0.1", 18996))
    k.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(d) + d)
    return k


def read(k):
    k.settimeout(10)
    out = b""
    while True:
        x = k.recv(4096)
        if not x:
            return out
        out += x


first = send("first")
time.sleep(1)
leaver = send("leaver")
time.sleep(0.5)
patient = send("patient")
time.sleep(1.5)
leaver.close()  # gives up while queued
time.sleep(1.5)
left = time.time()
first.close()  # gives up while running
reply = read(patient)
streamer = send("stream", True)
time.sleep(2)
left2 = time.time()
streamer.close()
time.sleep(3)
p.terminate()
checks = {
    "queued request that was abandoned never reached the model": "leaver" not in seen,
    "running request is cancelled when its client leaves": ended.get("first", (False, 0))[0] and ended["first"][1] - left < 3,
    "running stream is cancelled when its client leaves": ended.get("stream", (False, 0))[0] and ended["stream"][1] - left2 < 3,
    "waiting request is served next": b'"ok"' in reply,
    "one at a time, in order": seen == ["first", "patient", "stream"],
}
for k, v in checks.items():
    print("PASS" if v else "FAIL", k)
sys.exit(not all(checks.values()))
