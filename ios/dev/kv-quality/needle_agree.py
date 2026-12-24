#!/usr/bin/env python3
"""KV codec quality check against a running OpenAI-style server.

Two tests, both greedy (temperature 0):
  needle  - a 6-digit code hidden at several depths of ~N tokens of filler;
            score = fraction retrieved exactly.
  agree   - fixed prompts, 128-token greedy replies; compared later against
            the dense reply (common-prefix characters / dense length).
Writes JSON to argv[2]."""
import json, sys, time, random, urllib.request

base = sys.argv[1]
out = sys.argv[2]
filler_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 6000

def chat(messages, max_tokens):
    body = json.dumps({"model": "m", "messages": messages, "max_tokens": max_tokens,
                       "temperature": 0, "stream": False,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        j = json.load(r)
    msg = j["choices"][0]["message"]
    text = ((msg.get("reasoning_content") or "") + " || " + (msg.get("content") or "")).strip(" |")
    return text, time.time() - t, j.get("usage", {})

rng = random.Random(7)
words = ("the river bends past old stone walls where merchants once traded salt and copper "
         "under a pale sky while children counted boats and the bells of the harbor rang twice").split()
def filler(n_words):
    return " ".join(rng.choice(words) for _ in range(n_words))

results = {"needle": [], "agree": []}
n_words = int(filler_tokens * 0.75)
for depth in [0.1, 0.3, 0.5, 0.7, 0.9]:
    code = str(rng.randint(100000, 999999))
    a = int(n_words * depth)
    text = filler(a) + f" The secret access code is {code}. " + filler(n_words - a)
    q = text + "\n\nWhat is the secret access code mentioned above? Answer with only the 6-digit code."
    try:
        reply, secs, usage = chat([{"role": "user", "content": q}], 400)
    except Exception as e:
        reply, secs, usage = f"ERROR {e}", 0, {}
    ok = code in reply
    results["needle"].append({"depth": depth, "code": code, "reply": reply[:200], "ok": ok, "seconds": secs, "usage": usage})
    print("needle", depth, ok, repr(reply[-60:]), f"{secs:.1f}s", flush=True)

prompts = [
    "Explain how a refrigerator works in one detailed paragraph.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "List the first 15 prime numbers and explain how you would check whether 221 is prime.",
    "Summarize the causes of the French Revolution for a high school student.",
]
for p in prompts:
    try:
        reply, secs, usage = chat([{"role": "user", "content": p}], 128)
    except Exception as e:
        reply, secs, usage = f"ERROR {e}", 0, {}
    results["agree"].append({"prompt": p, "reply": reply, "seconds": secs, "usage": usage})
    print("agree", f"{secs:.1f}s", repr(reply[-60:]), flush=True)

json.dump(results, open(out, "w"), indent=1)
