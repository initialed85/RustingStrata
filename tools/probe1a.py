#!/usr/bin/env python3
"""4-way greedy aggregate decode probe for the rdna4-perf Phase 1A work.

Same request shape as tools/loadtest.py (temperature 0, distinct prompts, streamed) but sends the
dev server's `x-api-key`. Prints the aggregate decode tok/s (sum of completion tokens / wall) for
`--clients` concurrent greedy requests, like loadtest.py's `total_tok_s` column.

    tools/probe1a.py --url http://127.0.0.1:18088 --api-key Password1 --clients 4 --max-tokens 256
"""
import argparse, http.client, json, statistics, threading, time, urllib.parse

TOPICS = ["rivers", "volcanoes", "bridges", "bread", "chess", "tides", "glass", "maps", "clocks", "wool", "salt",
          "bees", "paper", "rope", "copper", "rain"]


def prompt_for(i, long_tokens):
    """Short essay prompt, or a ~`long_tokens`-token prompt (repeated filler) to make the probe
    prefill-dominated like the cited 65 tok/s baseline (4x2771-token prompts, 128 tok out)."""
    base = f"Request {i}. Write a long, detailed essay about {TOPICS[i % len(TOPICS)]}."
    if long_tokens <= 0:
        return base
    # ~4 chars/token filler; repeat a paragraph until the target length is reached.
    para = ("The river winds through the valley, carrying silt from the mountains to the sea. "
            "Volcanoes build new land; bridges connect what was apart; bread feeds the body. "
            "Chess is a battle of minds; tides obey the moon; glass is sand made clear. "
            "Maps are stories of place; clocks measure the unseen; wool keeps the warm. "
            "Salt preserves; bees pollinate; paper records; rope binds; copper conducts.\n\n")
    reps = max(1, long_tokens // 60)
    return base + " " + (para * reps)[: long_tokens * 4]


def one(url, key, i, max_tokens, out, long_tokens=0):
    u = urllib.parse.urlparse(url)
    body = json.dumps({"stream": True, "stream_options": {"include_usage": True}, "max_tokens": max_tokens,
                       "temperature": 0,
                       "chat_template_kwargs": {"enable_thinking": False},
                       "messages": [{"role": "user", "content": prompt_for(i, long_tokens)}]})
    t0 = time.monotonic()
    first = tokens = None
    try:
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=3600)
        headers = {"Content-Type": "application/json"}
        if key:
            headers["x-api-key"] = key
        c.request("POST", "/v1/chat/completions", body, headers)
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {r.read(200)!r}")
        for line in r:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            j = json.loads(line[6:])
            d = (j.get("choices") or [{}])[0].get("delta") or {}
            if first is None and (d.get("content") or d.get("reasoning_content")):
                first = time.monotonic()
            if j.get("usage"):
                tokens = j["usage"]["completion_tokens"]
        out[i] = (t0, first, time.monotonic(), tokens)
    except Exception as e:
        out[i] = e


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--url", default="http://127.0.0.1:18088")
    a.add_argument("--api-key", default="")
    a.add_argument("--clients", type=int, default=4)
    a.add_argument("--max-tokens", type=int, default=256)
    a.add_argument("--long-prompt-tokens", type=int, default=0, help="filler length per prompt (0=short essay prompt)")
    a = a.parse_args()
    out = [None] * a.clients
    th = [threading.Thread(target=one, args=(a.url, a.api_key, i, a.max_tokens, out, a.long_prompt_tokens)) for i in range(a.clients)]
    t0 = time.monotonic()
    for t in th:
        t.start()
    for t in th:
        t.join()
    wall = time.monotonic() - t0
    ok = [r for r in out if isinstance(r, tuple) and r[1] and r[3]]
    for e in sorted({str(r) for r in out if not isinstance(r, tuple)}):
        print(f"  failed ({sum(str(r) == e for r in out)}): {e}")
    if not ok:
        print(f"{a.clients} 0"); return
    ttft = [r[1] - r[0] for r in ok]
    each = [(r[3] - 1) / (r[2] - r[1]) for r in ok if r[2] > r[1]]
    print(f"clients={a.clients} ok={len(ok)} total_tok_s={sum(r[3] for r in ok) / wall:.1f} "
          f"ttft={statistics.median(ttft):.2f}/{max(ttft):.2f} "
          f"per_req_tok_s={statistics.median(each):.1f}/{min(each):.1f} wall={wall:.1f}")


if __name__ == "__main__":
    main()