"""Sample the local Qwen counters without adding RPCs in the execution loop."""

import time
import re
import json
import http.client

c = http.client.HTTPConnection("127.0.0.1", 26793, timeout=3)
prev = None
pattern = re.compile(
    r"^vllm:(request_(?:inference_time_seconds|prefill_time_seconds|decode_time_seconds|prompt_tokens|generation_tokens|prefill_kv_computed_tokens)|spec_decode_num_(?:drafts|draft_tokens|accepted_tokens))_(sum|count|total)\{[^}]*\}\s+(\S+)",
    re.M,
)
while True:
    try:
        a = time.perf_counter()
        c.request("GET", "/metrics")
        s = c.getresponse().read().decode()
        b = time.perf_counter()
        d = {}
        for k, suffix, v in pattern.findall(s):
            key = k + "_" + suffix
            d[key] = d.get(key, 0) + float(v)
        if d != prev:
            print(json.dumps(dict(t=b, start=a, counters=d)), flush=True)
            prev = d
    except OSError:
        c.close()
    time.sleep(0.050)
