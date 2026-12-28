#!/usr/bin/env python3
"""Front door for the local model on the agents' endpoint. Stdlib only.

Forwards to the first upstream that answers (NemoChonk through the tunnel, else Ling), and rewrites the request's model
name to whatever that upstream serves, so old and new names both work. NemoChonk refuses response_format JSON modes,
so for it they become an instruction in the system message (non-streaming replies also lose code fences).
Logs one line per request: no bodies.
"""
import http.client
import relay_responses as responses
import json
import os
import re
import select
import socket
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BIND = os.environ.get("RELAY_BIND", "127.0.0.1:18888")
UPSTREAMS = os.environ.get("RELAY_UPSTREAMS", "127.0.0.1:18890,127.0.0.1:8899").split(",")
CACHE = {"at": 0.0, "up": None, "model": None}
CHATS = ("/v1/responses", "/v1/chat/completions", "/v1/completions", "/v1/messages")
SLOTS = int(os.environ.get("RELAY_SLOTS", "16"))  # the model's own slot count


def connect(up, timeout):
    host, port = up.rsplit(":", 1)
    return http.client.HTTPConnection(host, int(port), timeout=timeout)


def upstream(force=False, metadata=None):
    if not force and CACHE["up"] and time.time() - CACHE["at"] < 5:
        return CACHE["up"], CACHE["model"]
    for up in UPSTREAMS:
        try:
            c = connect(up, 4)
            c.request("GET", "/v1/models")
            r = c.getresponse()
            info = json.loads(r.read())["data"][0]
            model = info["id"]
            if r.status != 200 or not isinstance(model, str) or not model:
                continue
            if metadata is not None:
                metadata.update(info)
            c.close()
            CACHE.update(at=time.time(), up=up, model=model)
            return up, model
        except (OSError, TypeError, ValueError, KeyError, IndexError, http.client.HTTPException):
            continue
    CACHE.update(up=None, model=None)
    return None, None


def json_instruction(rf):
    text = "Reply with only one valid JSON value, with no prose before or after it and no code fences."
    schema = (rf.get("json_schema") or {}).get("schema")
    if schema:
        text += " It must match this JSON Schema: " + json.dumps(schema, separators=(",", ":"))
    return text


def adapt(body, model):
    """Returns (body, unfence). Mutates only what the upstream needs."""
    body["model"] = model
    rf = body.get("response_format")
    if not model.startswith("NemoChonk") or not isinstance(rf, dict) or rf.get("type") not in ("json_object", "json_schema"):
        return body, False
    del body["response_format"]
    msgs = list(body.get("messages") or [])
    note = json_instruction(rf)
    if msgs and msgs[0].get("role") in ("system", "developer"):
        first = dict(msgs[0])
        if isinstance(first.get("content"), list):
            first["content"] = first["content"] + [{"type": "text", "text": note}]
        else:
            first["content"] = f"{first.get('content') or ''}\n\n{note}"
        msgs[0] = first
    else:
        msgs.insert(0, {"role": "system", "content": note})
    body["messages"] = msgs
    return body, True


def unfence_reply(data):
    try:
        o = json.loads(data)
        for ch in o.get("choices") or []:
            content = (ch.get("message") or {}).get("content")
            if content:
                m = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", content, re.S)
                ch["message"]["content"] = m.group(1) if m else content.strip()
        return json.dumps(o).encode()
    except (ValueError, AttributeError, TypeError, KeyError):
        return data


def client_left(sock):
    """True once the client has closed its connection."""
    poller = select.poll()
    poller.register(sock, select.POLLIN)
    try:
        return bool(poller.poll(0)) and sock.recv(1, socket.MSG_PEEK) == b""
    except OSError:
        return True


class Gate:
    """First come, first served. Requests wait here, not inside the model: the model keeps (and works on) an
    abandoned queued request before it drops it, while one that leaves this queue costs nothing."""

    def __init__(self, slots):
        self.free, self.queue, self.cond = slots, deque(), threading.Condition()

    def enter(self, sock):
        ticket = object()
        with self.cond:
            self.queue.append(ticket)
            while not (self.free and self.queue[0] is ticket):
                self.cond.wait(1.0)
                if client_left(sock):
                    self.queue.remove(ticket)
                    self.cond.notify_all()
                    return False
            self.queue.popleft()
            self.free -= 1
            self.cond.notify_all()
            return True

    def leave(self):
        with self.cond:
            self.free += 1
            self.cond.notify_all()


GATE = Gate(SLOTS)


def cancel_if_client_leaves(client, server_sock, done, gone):
    """Closes the model's side when the client hangs up, so the model drops the running request."""
    while not done.wait(1.0):
        if client_left(client) and not done.is_set():
            gone.set()
            try:
                server_sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            return


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 120

    def log_message(self, *a):
        pass

    def reply(self, code, data, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def fail(self, code, message):
        self.reply(code, json.dumps({"error": {"message": message, "type": "relay_error"}}).encode())

    def do_GET(self):
        path = self.path.split("?")[0]
        if path not in ("/status", "/v1/models"):
            return self.forward("GET", None)
        info = {}
        up, model = upstream(force=True, metadata=info)
        if not up:
            return self.fail(503, "no model server is up")
        alias = "spark-local"
        result = dict(alias=alias, active_model=model)
        if path == "/v1/models":
            rows = [dict(info, id=alias, owned_by=model)]
            if model != alias:
                rows.append(info)
            result = dict(object="list", data=rows)
        self.reply(200, json.dumps(result).encode())

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or -1)
        except ValueError:
            n = -1
        if not 0 <= n <= 64 * 1024 * 1024:
            return self.fail(411 if n < 0 else 413, "Content-Length required, at most 64 MiB")
        self.forward("POST", self.rfile.read(n))

    def forward(self, method, raw):
        t0, status, stream, unfence, up = time.time(), 0, False, False, None
        bridge = method == "POST" and self.path.split("?")[0] == "/v1/responses"
        t1 = None
        self.close_connection = True
        conn = None
        done, gone, slot = threading.Event(), threading.Event(), False
        req_model, reply_model = None, None
        try:
            up, model = upstream()
            if not up:
                status = 503
                return self.fail(503, "no model server is up")
            if method == "POST" and self.path.split("?")[0] in CHATS:
                try:
                    body = json.loads(raw)
                    req_model = body.get("model")
                    if bridge:
                        body = responses.chat_request(body)
                    stream = bool(body.get("stream"))
                    body, unfence = adapt(body, model)
                    reply_model = "spark-local" if req_model == "spark-local" else model
                    raw = json.dumps(body).encode()
                except (ValueError, AttributeError, TypeError, KeyError):
                    status = 400
                    return self.fail(400, "invalid or unsupported request body")
            headers = {"Content-Type": self.headers.get("Content-Type") or "application/json", "Connection": "close"}
            for k in ("Authorization", "x-api-key", "anthropic-version", "Accept"):
                if self.headers.get(k):
                    headers[k] = self.headers[k]
            if method == "POST" and self.path.split("?")[0] in CHATS:
                slot = GATE.enter(self.connection)
                if not slot:
                    status = 499
                    return
                t1 = time.time()
            conn = connect(up, 3600)
            conn.request(method, "/v1/chat/completions" if bridge else self.path, raw, headers)
            threading.Thread(target=cancel_if_client_leaves, args=(self.connection, conn.sock, done, gone), daemon=True).start()
            r = conn.getresponse()
            status = r.status
            ctype = r.getheader("Content-Type") or "application/json"
            if "text/event-stream" not in ctype:
                data = r.read()
                if gone.is_set():
                    status = 499
                    return
                if bridge and status == 200:
                    try:
                        data = json.dumps(responses.convert([json.loads(data)], reply_model or model)).encode()
                    except (ValueError, TypeError, KeyError):
                        status = 502
                        return self.fail(status, "invalid upstream completion")
                if unfence and status == 200:
                    data = unfence_reply(data)
                if status == 200 and req_model == "spark-local":
                    try:
                        obj = json.loads(data)
                        if isinstance(obj, dict) and "model" in obj:
                            obj["model"] = "spark-local"
                            data = json.dumps(obj).encode()
                    except ValueError:
                        pass
                return self.reply(status, data, ctype)
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            if bridge and status == 200:
                def emit(evt):
                    self.wfile.write(f"event: {evt['type']}\ndata: {json.dumps(evt)}\n\n".encode())
                    self.wfile.flush()
                try:
                    responses.convert(responses.chunks(r), reply_model or model, emit)
                except (ValueError, TypeError, KeyError):
                    status = 502
                    emit(dict(type="error", code="server_error", message="invalid upstream stream"))
                return
            while True:
                chunk = r.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
            if gone.is_set():
                status = 499
        except (BrokenPipeError, ConnectionResetError):
            status = status or 499
        except (OSError, http.client.HTTPException) as e:
            if gone.is_set():
                status = 499
                return
            CACHE["at"] = 0.0
            if not status:
                status = 502
                try:
                    self.fail(502, f"model server error: {type(e).__name__}")
                except OSError:
                    pass
            else:
                status = 599  # broke mid-stream
        finally:
            done.set()
            if conn:
                conn.close()
            if slot:
                GATE.leave()
            if self.path not in ("/health", "/metrics", "/v1/models"):
                print(f"{time.strftime('%F %T')} {method} {self.path} {status} {time.time() - t0:.1f}s queued={(t1 or time.time()) - t0:.1f}s client={self.client_address[0]} stream={int(stream)} json={int(unfence)} up={up}", flush=True)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128
    allow_reuse_address = True


if __name__ == "__main__":
    host, port = BIND.rsplit(":", 1)
    print(f"relay on {BIND} -> {UPSTREAMS}", flush=True)
    Server((host, int(port)), Handler).serve_forever()
