#!/usr/bin/env python3
"""Quality probe. Usage: quality.py <base_url> <model> <out.json> [keyfile]
Sequential, temperature 0 (batching changes numerics, so one request at a time).
Part A: auto-scored questions (substring / executed-code checks). Part B: open-ended prompts saved verbatim so
configs can be compared for divergence."""
import json, sys, time, subprocess, tempfile, os, urllib.request
THINK = os.environ.get("THINK", "off")  # off: chat_template_kwargs enable_thinking=false; on: true

base, model, outp = sys.argv[1], sys.argv[2], sys.argv[3]
key = open(sys.argv[4]).read().strip() if len(sys.argv) > 4 else None

def ask(prompt, max_tokens=300):
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": THINK == "on"}, "messages": [{"role": "user", "content": prompt}]}
    h = {"Content-Type": "application/json"}
    if key: h["Authorization"] = "Bearer " + key
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), h), timeout=900))
    m = r["choices"][0]["message"]
    # some engines think first: keep the answer text, report how many tokens went to reasoning
    ask.reasoning = (r["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    ask.finish = r["choices"][0].get("finish_reason")
    return m.get("content") or "", r["usage"]["completion_tokens"], time.time() - t

QA = [  # (id, prompt, any-of expected substrings, lowercase compare)
 ("mul", "What is 17*23? Answer with just the number.", ["391"]),
 ("mul2", "What is 123456789*9? Answer with just the number.", ["1111111101"]),
 ("sqrt", "What is the square root of 1764? Answer with just the number.", ["42"]),
 ("capital", "What is the capital of Australia? One word.", ["canberra"]),
 ("tungsten", "What is the chemical symbol for tungsten? Answer with just the symbol.", ["w"]),
 ("ww2", "In what year did World War II end? Answer with just the year.", ["1945"]),
 ("syllog", "All bloops are razzies and all razzies are lazzies. Are all bloops definitely lazzies? Answer yes or no first.", ["yes"]),
 ("batball", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost? Answer with just the number.", ["5"]),
 ("straw", "How many times does the letter r appear in the word strawberry? Answer with just the number.", ["3"]),
 ("pct", "What is 15% of 240? Answer with just the number.", ["36"]),
 ("prime", "What is the smallest prime number greater than 89? Answer with just the number.", ["97"]),
 ("days", "If today is Wednesday, what day of the week is it 100 days from now? Answer with just the day.", ["friday"]),
]
CODE = [  # prompt, python test appended after the model's code
 ("is_prime", "Write a Python function is_prime(n) that returns True if n is prime. Output only the code in one python code block.",
  "assert [n for n in range(30) if is_prime(n)]==[2,3,5,7,11,13,17,19,23,29]\nassert not is_prime(1) and not is_prime(0) and is_prime(97)"),
 ("fib", "Write a Python function fib(n) returning the n-th Fibonacci number with fib(0)=0, fib(1)=1. Output only the code in one python code block.",
  "assert [fib(i) for i in range(10)]==[0,1,1,2,3,5,8,13,21,34]\nassert fib(30)==832040"),
 ("rev_words", "Write a Python function rev_words(s) that reverses the order of words in a string, e.g. 'a b c' -> 'c b a'. Output only the code in one python code block.",
  "assert rev_words('a b c')=='c b a'\nassert rev_words('hello')=='hello'\nassert rev_words('one two')=='two one'"),
]
OPEN = [
 "Explain how the TCP three-way handshake works.",
 "Summarize the main causes of World War I in about 150 words.",
 "Explain the difference between a process and a thread to a new programmer.",
 "Write a short story opening (about 120 words) set on a research vessel at night.",
 "Compare PostgreSQL and SQLite for a small web application. Give a recommendation.",
 "Explain how public-key encryption lets two strangers communicate securely.",
 "Give me a 5-step plan to learn to read music from scratch.",
 "Explain why the sky is blue and why sunsets are red.",
]

def extract_code(t):
    if "```" in t:
        parts = t.split("```")
        c = parts[1]
        return c[6:] if c.startswith("python") else c
    return t

out = {"qa": {}, "code": {}, "open": {}, "toks": 0, "secs": 0.0}
for qid, p, exp in QA:
    txt, n, dt = ask(p, 1500)
    ok = any(e in txt.lower() for e in exp)
    out["qa"][qid] = {"ok": ok, "text": txt[:160], "reasoning": ask.reasoning, "finish": ask.finish, "n": n}; out["toks"] += n; out["secs"] += dt
for cid, p, test in CODE:
    txt, n, dt = ask(p, 1500)
    code = extract_code(txt)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "t.py"); open(f, "w").write(code + "\n" + test + "\n")
        try:
            r = subprocess.run([sys.executable, "-I", f], capture_output=True, timeout=10, cwd=d)
            ok = r.returncode == 0
        except Exception:
            ok = False
    out["code"][cid] = {"ok": ok, "text": txt[:300], "reasoning": ask.reasoning, "finish": ask.finish, "n": n}; out["toks"] += n; out["secs"] += dt
for i, p in enumerate(OPEN if THINK == "off" else []):
    txt, n, dt = ask(p, 300)
    out["open"][str(i)] = {"text": txt, "n": n}; out["toks"] += n; out["secs"] += dt
json.dump(out, open(outp, "w"), indent=1)
qa_ok = sum(v["ok"] for v in out["qa"].values()); code_ok = sum(v["ok"] for v in out["code"].values())
print(f"saved {outp}: qa {qa_ok}/{len(QA)}  code {code_ok}/{len(CODE)}  single-stream {out['toks']/out['secs']:.1f} tok/s over {out['toks']} tokens")
