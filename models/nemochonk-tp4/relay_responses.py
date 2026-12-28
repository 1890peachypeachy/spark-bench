"""Stateless Responses subset for text and function tools on a Chat upstream."""
import json
import time
import uuid


def chat_request(req):
    if req.get("previous_response_id") or req.get("background") or req.get("conversation"):
        raise ValueError("Send full input history")
    msgs = []
    if req.get("instructions"):
        msgs.append(dict(role="system", content=req["instructions"]))
    items = req["input"]
    if isinstance(items, str):
        items = [dict(role="user", content=items)]
    for it in items:
        kind = it.get("type", "message")
        if kind == "reasoning":
            continue
        if kind == "function_call":
            call = dict(id=it["call_id"], type="function",
                        function=dict(name=it["name"], arguments=it["arguments"]))
            if msgs and msgs[-1].get("tool_calls"):
                msgs[-1]["tool_calls"].append(call)
            else:
                msgs.append(dict(role="assistant", content=None, tool_calls=[call]))
        elif kind == "function_call_output":
            out = it["output"]
            msgs.append(dict(role="tool", tool_call_id=it["call_id"],
                             content=out if isinstance(out, str) else json.dumps(out)))
        elif kind == "message":
            content = it["content"]
            if isinstance(content, list):
                content = "\n".join(part["text"] for part in content)
            role = it["role"]
            msgs.append(dict(role="system" if role == "developer" else role, content=content))
        else:
            raise ValueError("Unsupported item")
    body = dict(messages=msgs, stream=bool(req.get("stream")))
    for key in ("temperature", "top_p", "tool_choice", "parallel_tool_calls"):
        if key in req and req[key] is not None:
            body[key] = req[key]
    if req.get("max_output_tokens"):
        body["max_tokens"] = req["max_output_tokens"]
    if req.get("tools"):
        body["tools"] = []
        for t in req["tools"]:
            if t["type"] != "function":
                raise ValueError("Only function tools supported")
            fn = {k: t[k] for k in ("name", "description", "parameters", "strict") if k in t}
            body["tools"].append(dict(type="function", function=fn))
        if isinstance(body.get("tool_choice"), dict):
            body["tool_choice"] = dict(type="function", function=dict(name=body["tool_choice"]["name"]))
    if body["stream"]:
        body["stream_options"] = {"include_usage": True}
    return body


def convert(source, model, emit=None):
    uid = uuid.uuid4().hex
    response = dict(id="resp_"+uid, object="response", created_at=int(time.time()),
                    model=model, status="in_progress", output=[], error=None)
    seq = 0

    def event(kind, **data):
        nonlocal seq
        if emit:
            emit(dict(type="response."+kind, sequence_number=seq, **data))
            seq += 1

    event("created", response=response)
    event("in_progress", response=response)
    msg = None
    calls = {}
    finish = None
    usage = {}
    for chunk in source:
        if chunk.get("error"):
            raise ValueError("upstream error")
        usage = chunk.get("usage") or usage
        if not chunk.get("choices"):
            continue
        c = chunk["choices"][0]
        finish = c.get("finish_reason") or finish
        d = c.get("delta") or c.get("message") or {}
        if d.get("content"):
            if msg is None:
                msg = dict(id="msg_"+uid, type="message", role="assistant", status="in_progress", content=[])
                response["output"].append(msg)
                event("output_item.added", output_index=0, item=msg)
                part = dict(type="output_text", text="", annotations=[])
                msg["content"].append(part)
                pos = dict(item_id=msg["id"], output_index=0, content_index=0)
                event("content_part.added", part=part, **pos)
            part["text"] += d["content"]
            event("output_text.delta", delta=d["content"], **pos)
        for i, tc in enumerate(d.get("tool_calls") or []):
            index = tc.get("index", i)
            call = calls.setdefault(index, dict(type="function_call", id=f"fc_{uid}_{index}",
                                                call_id="", name="", arguments="", status="in_progress"))
            fn = tc.get("function") or {}
            call["call_id"] = tc.get("id") or call["call_id"]
            call["name"] += fn.get("name") or ""
            call["arguments"] += fn.get("arguments") or ""
    if not finish:
        raise ValueError("incomplete stream")
    if msg:
        event("output_text.done", text=part["text"], **pos)
        event("content_part.done", part=part, **pos)
        msg["status"] = "completed"
        event("output_item.done", output_index=0, item=msg)
    for call in calls.values():
        idx = len(response["output"])
        if not call["name"] or not call["call_id"]:
            raise ValueError("missing function identity")
        args = call["arguments"]
        event("output_item.added", output_index=idx, item=dict(call, arguments=""))
        event("function_call_arguments.delta", item_id=call["id"], output_index=idx, delta=args)
        event("function_call_arguments.done", item_id=call["id"], output_index=idx, arguments=args)
        call["status"] = "completed"
        response["output"].append(call)
        event("output_item.done", output_index=idx, item=call)
    if usage:
        response["usage"] = dict(input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
                                 total_tokens=usage["total_tokens"],
                                 input_tokens_details=dict(cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
                                 output_tokens_details=dict(reasoning_tokens=0))
    response["status"] = "completed"
    if finish == "length":
        response.update(status="incomplete", incomplete_details=dict(reason="max_output_tokens"))
    event(response["status"], response=response)
    return response


def chunks(r):
    for line in r:
        if line.startswith(b"data:"):
            data = line[5:].strip()
            if data == b"[DONE]":
                return
            yield json.loads(data)
