import json
import sys
import urllib.request as http

base = sys.argv[1]
def send(body):
    req = http.Request(base+"/v1/responses", data=json.dumps(dict(model="spark-local", max_output_tokens=256, **body)).encode(), headers={"Content-Type":"application/json"})
    with http.urlopen(req, timeout=150) as r:
        if body.get("stream"):
            events = [json.loads(line[5:]) for line in r if line.startswith(b"data:")]
            print(r.status, events[0]["type"], events[-1]["type"], len(events), flush=True)
            assert events[-1]["type"] == "response.completed"
            return events[-1]["response"]["output"][0]
        return json.load(r)["output"][0]

model = json.load(http.urlopen(base+"/status"))["active_model"]
assert [x["id"] for x in json.load(http.urlopen(base+"/v1/models"))["data"]] == ["spark-local",model]
print(model, flush=True)
assert "OK" in send(dict(input="Reply with just OK",stream=True))["content"][0]["text"]
tool = dict(type="function", name="check_number", description="Check a number",parameters=dict(type="object",properties=dict(n=dict(type="integer")),required=["n"]))
q = dict(role="user",content="Call check_number with n=23. After the tool returns, reply with just its result.")
call = send(dict(input=[q],tools=[tool],stream=True,tool_choice="required"))
assert call["name"]=="check_number" and json.loads(call["arguments"])["n"]==23
out = dict(type="function_call_output",call_id=call["call_id"],output="6729")
assert "6729" in send(dict(input=[q,call,out],tools=[tool]))["content"][0]["text"]
print("PASS tool round trip")
