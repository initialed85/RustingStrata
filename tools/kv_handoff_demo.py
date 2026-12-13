#!/usr/bin/env python3
"""KV-state handoff demo: prefill a long "compacted" context on one server, push its state to another, and show
the other server answering a new turn from it without the prefill.

    tools/kv_handoff_demo.py --src http://mac:8088 --dst http://linux:8088 --key Password1

Steps (standard library only; run it from any machine that reaches both servers):
  1. Cold reference: the destination answers the context + a new user turn from scratch (context A).
  2. Handoff: the source prefills context B (same text, another nonce, so nothing is cached anywhere) with
     POST /v1/state/prefill, then pushes the parked state to the destination (POST /v1/state/{id}/push).
  3. Warm: the destination answers context B + the same new turn; usage.prompt_tokens_details.cached_tokens must
     equal the prefix the source parked (the server log shows "N cached").
Contexts A and B differ only in a nonce in the system prompt, so the cold and warm requests are the same size.
"""
import argparse, json, os, secrets, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def call(url, key, path, body=None, timeout=3600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data=data, method="POST" if data is not None else "GET",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"{path}: HTTP {e.code}: {e.read().decode(errors='replace')}")


def chat(url, key, messages, effort, max_tokens):
    """Streamed chat: (seconds to the first token, the reply text, usage, server timings)."""
    body = {"messages": messages, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": max_tokens,
            "temperature": 0, "reasoning_effort": effort}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    t0, ttft, text, usage, timings = time.time(), None, "", {}, {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece and ttft is None:
                    ttft = time.time() - t0
                text += d.get("content") or ""
            usage = ev.get("usage") or usage
            timings = ev.get("timings") or timings
    return ttft, text.strip(), usage, timings


def context(nonce, chars):
    """A system prompt and a long "summary of earlier work" made of the repo's docs, about chars/3.6 tokens."""
    docs = os.path.join(HERE, "..", "docs")
    text = ""
    for f in sorted(os.listdir(docs)):
        if f.endswith(".md"):
            text += f"\n\n## From {f}\n\n" + open(os.path.join(docs, f), encoding="utf-8").read()
        if len(text) >= chars:
            break
    return [
        {"role": "system", "content": f"You are a coding assistant working on RustingStrata. Session {nonce}."},
        {"role": "user", "content": "Here is the compacted summary of our work so far:\n" + text[:chars]},
        {"role": "assistant", "content": "Understood: I have the summary and will answer from it."},
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="server that prefills (e.g. the Mac)")
    ap.add_argument("--dst", required=True, help="server that answers from the pushed state")
    ap.add_argument("--key", default="Password1", help="API key of both servers")
    ap.add_argument("--src-key"), ap.add_argument("--dst-key")
    ap.add_argument("--push-to", help="the destination's URL as the source reaches it (default --dst)")
    ap.add_argument("--chars", type=int, default=70000, help="size of the compacted summary in characters (~27k tokens of these docs)")
    ap.add_argument("--effort", default="off", help="reasoning_effort for prefill and chat (they must match)")
    ap.add_argument("--max-tokens", type=int, default=60)
    ap.add_argument("--skip-cold", action="store_true")
    a = ap.parse_args()
    sk, dk = a.src_key or a.key, a.dst_key or a.key
    turn = {"role": "user", "content": "From the summary: which GPU does the HIP section say the HIP backend targets, and why would someone pick it over Vulkan? Two sentences."}
    out = {}

    if not a.skip_cold:
        ctx = context(secrets.token_hex(6), a.chars)
        print(f"cold: {a.dst} answers {len(ctx[1]['content'])} characters of context + a new turn from scratch ...", flush=True)
        ttft, text, usage, tm = chat(a.dst, dk, ctx + [turn], a.effort, a.max_tokens)
        out["cold"] = {"ttft_s": ttft, "prompt_tokens": usage.get("prompt_tokens"), "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"), "server_prompt_ms": tm.get("prompt_ms"), "reply": text}
        print(f"  TTFT {ttft:.2f} s, prompt {usage.get('prompt_tokens')} tokens, {out['cold']['cached']} cached\n  reply: {text[:200]}", flush=True)

    ctx = context(secrets.token_hex(6), a.chars)
    body = {"messages": ctx, "reasoning_effort": a.effort}
    print(f"prefill on {a.src} ...", flush=True)
    t = time.time()
    p = call(a.src, sk, "/v1/state/prefill", body)
    p["wall_s"] = time.time() - t
    print(f"  state {p['id']}: {p['tokens']} tokens in {p['wall_s']:.1f} s ({p['tokens'] / p['wall_s']:.0f} tok/s), {p['bytes'] / 1e6:.0f} MB parked"
          + (f"; {p['trimmed']} trailing tokens not reusable: {p['note']}" if p.get("trimmed") else ""), flush=True)
    print(f"push to {a.push_to or a.dst} ...", flush=True)
    t = time.time()
    s = call(a.src, sk, f"/v1/state/{p['id']}/push", {"to": a.push_to or a.dst, "api_key": dk})
    s["wall_s"] = time.time() - t
    r = s["remote"]
    print(f"  {s['bytes'] / 1e6:.0f} MB in {s['timings']['transfer_ms'] / 1e3:.1f} s ({s['bytes'] / 1e6 / (s['timings']['transfer_ms'] / 1e3):.1f} MB/s, export {s['timings']['export_ms']:.0f} ms); "
          f"import on the destination {r['timings']['import_ms']:.0f} ms, {r['evicted']} state(s) evicted", flush=True)
    print(f"warm: {a.dst} answers the same context + turn ...", flush=True)
    ttft, text, usage, tm = chat(a.dst, dk, ctx + [turn], a.effort, a.max_tokens)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    out.update(prefill=p, push=s, warm={"ttft_s": ttft, "prompt_tokens": usage.get("prompt_tokens"), "cached": cached, "server_prompt_ms": tm.get("prompt_ms"), "reply": text})
    print(f"  TTFT {ttft:.2f} s, prompt {usage.get('prompt_tokens')} tokens, {cached} cached\n  reply: {text[:200]}", flush=True)
    hit = cached is not None and cached >= p["tokens"]
    print(f"\n{'HIT' if hit else 'MISS'}: the destination reused {cached} of the {p['tokens']} pushed tokens")
    if "cold" in out:
        print(f"TTFT cold {out['cold']['ttft_s']:.2f} s -> warm {ttft:.2f} s (+ source prefill {p['wall_s']:.1f} s, transfer {s['wall_s']:.1f} s, off the destination)")
    json.dump(out, open(os.environ.get("KVH_OUT", "/dev/null"), "w"), indent=1)
    sys.exit(0 if hit else 1)


if __name__ == "__main__":
    main()
