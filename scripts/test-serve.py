#!/usr/bin/env python3
"""Smoke-test the OpenAI-compatible server (scripts/serve_openai.py).

    python3 scripts/test-serve.py [--base http://127.0.0.1:18080/v1] [--big]

Checks /v1/models, a blocking completion, a streaming completion, and a tool
call. With --big it also sends a ~50 KiB prompt to measure prefill.
"""
import argparse
import json
import sys
import time
import urllib.request

TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file from disk",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


def post(base, path, body, stream=False):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    resp = urllib.request.urlopen(req, timeout=3600)
    if not stream:
        obj = json.loads(resp.read())
        return obj, time.monotonic() - t0
    chunks = []
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        chunks.append(json.loads(payload))
    return chunks, time.monotonic() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18080/v1")
    ap.add_argument("--big", type=int, default=0, help="extra filler characters")
    args = ap.parse_args()

    models = json.loads(urllib.request.urlopen(args.base + "/models", timeout=60).read())
    print("models:", [m["id"] for m in models["data"]])
    model = models["data"][0]["id"]

    body = {"model": model, "messages": [{"role": "user", "content": "Say hello in five words."}],
            "max_tokens": 32, "temperature": 0}
    if args.big:
        body["messages"].insert(0, {"role": "user", "content": "Filler: " + "lorem ipsum " * (args.big // 12)})
        body["messages"][0], body["messages"][1] = body["messages"][1], body["messages"][0]

    obj, dt = post(args.base, "/chat/completions", body)
    msg = obj["choices"][0]["message"]
    print(f"block: {dt:.1f}s usage={obj['usage']} reasoning={bool(msg.get('reasoning_content'))}")
    print("block content:", repr(msg.get("content")))

    chunks, dt = post(args.base, "/chat/completions", dict(body, stream=True), stream=True)
    text = "".join(
        c["choices"][0].get("delta", {}).get("content") or "" for c in chunks if c.get("choices")
    )
    print(f"stream: {dt:.1f}s chunks={len(chunks)} content={text!r}")

    tool_body = {
        "model": model,
        "messages": [{"role": "user", "content": "Read the file notes.txt, please."}],
        "tools": [TOOL],
        "tool_choice": "auto",
        "max_tokens": 128,
        "temperature": 0,
    }
    obj, dt = post(args.base, "/chat/completions", tool_body)
    choice = obj["choices"][0]
    print(f"tools: {dt:.1f}s finish={choice['finish_reason']}")
    print("calls:", json.dumps(choice["message"].get("tool_calls"), ensure_ascii=False))
    if not choice["message"].get("tool_calls"):
        print("WARNING: model did not emit a tool call", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
