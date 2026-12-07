#!/usr/bin/env python3
"""Measure TTFT and decode tok/s of the OpenAI-compatible server.

    python3 scripts/bench-serve.py --prompt-tokens 8000 --gen 128
    python3 scripts/bench-serve.py --sweep 1000,8000,32000,128000

Streaming request; TTFT is the time until the first content/reasoning delta,
decode speed is (tokens-1)/time after the first token. Token counts come from
the server's usage block, so they are exact.
"""
import argparse
import json
import sys
import time
import urllib.request


def run(base, model, prompt, gen, tools=False):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": gen,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        body["tools"] = [{"type": "function", "function": {
            "name": "noop", "description": "noop",
            "parameters": {"type": "object", "properties": {}}}}]
    req = urllib.request.Request(base + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    ttft = None
    n_chunks = 0
    usage = None
    with urllib.request.urlopen(req, timeout=7200) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                    n_chunks += 1
                    if ttft is None:
                        ttft = time.monotonic() - t0
    total = time.monotonic() - t0
    prompt_tokens = (usage or {}).get("prompt_tokens", 0)
    gen_tokens = (usage or {}).get("completion_tokens", n_chunks)
    dec = (total - (ttft or 0))
    tps = (gen_tokens - 1) / dec if dec > 0 and gen_tokens > 1 else 0.0
    return {
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen_tokens,
        "ttft_s": round(ttft or 0, 3),
        "total_s": round(total, 3),
        "prefill_tps": round(prompt_tokens / ttft, 1) if ttft else 0.0,
        "decode_tps": round(tps, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18080/v1")
    ap.add_argument("--model", default=None)
    ap.add_argument("--prompt-tokens", type=int, default=2000)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--sweep", default="")
    ap.add_argument("--tools", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    model = args.model
    if not model:
        data = json.loads(urllib.request.urlopen(args.base + "/models", timeout=60).read())
        model = data["data"][0]["id"]

    sizes = [int(x) for x in args.sweep.split(",") if x] or [args.prompt_tokens]
    out = []
    for n in sizes:
        filler = ("The quick brown fox jumps over the lazy dog. " * (n // 9 + 2))
        prompt = filler + "\n\nReply with exactly: ok"
        res = run(args.base, model, prompt, args.gen, tools=args.tools)
        res["requested"] = n
        if args.tag:
            res["tag"] = args.tag
        out.append(res)
        print(json.dumps(res, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
