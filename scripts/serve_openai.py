#!/usr/bin/env python3
"""OpenAI-compatible HTTP server in front of b70_engine --serve.

The native engine serve mode is a stdin/stdout protocol, not HTTP:

    R                      reset sequence
    F <ids...>             prefill; -> @@FED <n> <next_tok> <ms>
    G <max> <stop...>      generate; -> @@TOK <id> ... @@EOS <id> @@DONE <n> <ms>
    E <hex>                tokenize (special tokens parsed)
    D <ids...>             detokenize
    V                      -> @@VOCAB <n> + n hex piece lines
    O <key> <val>          runtime option
    Q                      quit

This server renders the model's own Jinja chat template (read from the GGUF),
tokenizes with E, streams @@TOK lines as OpenAI SSE chunks, and converts the
Qwen4 <tool_call> XML into OpenAI tool_calls. One request is in flight at a time
(the engine has a single KV sequence); requests are serialized.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import queue
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import jinja2

# --------------------------------------------------------------------------------------
# GGUF metadata (only the keys we need; tokenizer arrays are skipped, not decoded)
# --------------------------------------------------------------------------------------

_GGUF_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}


def read_gguf_meta(path: str, wanted: set[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise RuntimeError(f"{path}: not a GGUF file")
        struct.unpack("<I", f.read(4))  # version
        _n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

        def read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def skip_str() -> None:
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, 1)

        def read_value(t: int, keep: bool) -> Any:
            if t == 8:
                if keep:
                    return read_str()
                skip_str()
                return None
            if t == 9:
                at, n = struct.unpack("<IQ", f.read(12))
                if at == 8:
                    for _ in range(n):
                        skip_str()
                    return None
                f.seek(_GGUF_SIZES[at] * n, 1)
                return None
            size = _GGUF_SIZES[t]
            raw = f.read(size)
            return struct.unpack("<" + _GGUF_FMT[t], raw)[0] if keep else None

        for _ in range(n_kv):
            key = read_str()
            vtype = struct.unpack("<I", f.read(4))[0]
            if key in wanted:
                out[key] = read_value(vtype, True)
            else:
                read_value(vtype, False)
    return out


# --------------------------------------------------------------------------------------
# Chat template (transformers' `{% generation %}` tag is a no-op here)
# --------------------------------------------------------------------------------------

_GEN_OPEN = re.compile(r"\{%-?\s*generation\s*-?%\}")
_GEN_CLOSE = re.compile(r"\{%-?\s*endgeneration\s*-?%\}")


def _json_dumps(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False)


def build_template(source: str) -> jinja2.Template:
    src = _GEN_OPEN.sub("{% if true %}", source)
    src = _GEN_CLOSE.sub("{% endif %}", src)

    env = jinja2.Environment(undefined=jinja2.StrictUndefined, autoescape=False)
    env.filters["items"] = lambda d: d.items() if hasattr(d, "items") else d
    env.filters["tojson"] = _json_dumps

    def raise_exception(msg: str):
        raise ValueError(str(msg))

    env.globals["raise_exception"] = raise_exception
    return env.from_string(src)


# --------------------------------------------------------------------------------------
# Engine subprocess client
# --------------------------------------------------------------------------------------


class EngineError(RuntimeError):
    pass


class Engine:
    def __init__(self, argv: list[str], prepare_timeout: float, token_timeout: float):
        self.argv = argv
        self.prepare_timeout = prepare_timeout
        self.token_timeout = token_timeout
        self.proc: subprocess.Popen[str] | None = None
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.lock = threading.Lock()
        self.vocab: list[bytes] = []
        self.ready: dict[str, str] = {}
        self.epoch = 0
        self.start()

    # -- lifecycle ------------------------------------------------------------------
    def _reader(self) -> None:
        assert self.proc and self.proc.stdout
        for line in self.proc.stdout:
            self.lines.put(line.rstrip("\n"))
        self.lines.put(None)

    def start(self) -> None:
        self.epoch += 1
        sys.stderr.write("[serve] " + " ".join(self.argv) + "\n")
        self.proc = subprocess.Popen(
            self.argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            env=os.environ.copy(),
        )
        threading.Thread(target=self._reader, name="engine-reader", daemon=True).start()

        deadline = time.monotonic() + self.prepare_timeout
        while True:
            line = self._next_line(deadline, "engine start")
            if line.startswith("@@READY"):
                self.ready = dict(tok.split("=", 1) for tok in line.split()[1:] if "=" in tok)
                sys.stderr.write("[serve] " + line + "\n")
                break

        self._load_vocab()

    def _load_vocab(self) -> None:
        self._send("V")
        deadline = time.monotonic() + self.prepare_timeout
        head = self._next_line(deadline, "V")
        if not head.startswith("@@VOCAB "):
            raise EngineError(f"V: {head}")
        n = int(head.split()[1])
        vocab: list[bytes] = []
        for _ in range(n):
            hx = self._next_line(deadline, "V")
            vocab.append(bytes.fromhex(hx) if hx else b"")
        self.vocab = vocab
        sys.stderr.write(f"[serve] vocab {len(vocab)}\n")

    def stop(self) -> None:
        if not self.proc:
            return
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
                self.proc.wait(timeout=10)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        self.proc = None

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ensure(self) -> None:
        if not self.alive():
            sys.stderr.write("[serve] engine died, restarting\n")
            self.start()

    # -- io -------------------------------------------------------------------------
    def _send(self, cmd: str) -> None:
        assert self.proc and self.proc.stdin
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _next_line(self, deadline: float, what: str) -> str:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise EngineError(f"timeout waiting for {what}")
        try:
            line = self.lines.get(timeout=remaining)
        except queue.Empty:
            raise EngineError(f"timeout waiting for {what}") from None
        if line is None:
            raise EngineError(f"engine closed stdout while waiting for {what}")
        return line

    # -- commands -------------------------------------------------------------------
    def tokenize(self, text: str) -> list[int]:
        self._send("E " + text.encode("utf-8").hex())
        line = self._next_line(time.monotonic() + self.prepare_timeout, "E")
        if line.startswith("@@IDS"):
            return [int(t) for t in line[5:].split()]
        if line.startswith("@@ERR"):
            raise EngineError(line)
        raise EngineError(f"E: unexpected {line}")

    def reset(self) -> None:
        self._send("R")
        line = self._next_line(time.monotonic() + self.token_timeout, "R")
        if not line.startswith("@@OK"):
            raise EngineError(f"R: {line}")

    def prefill(self, ids: list[int]) -> int:
        self._send("F " + " ".join(str(i) for i in ids))
        line = self._next_line(time.monotonic() + self.prepare_timeout, "F")
        if line.startswith("@@FED"):
            return int(line.split()[2])
        if line.startswith("@@ERR"):
            raise EngineError(line)
        raise EngineError(f"F: unexpected {line}")

    def generate(self, max_new: int, stops: list[int], on_token):
        """Streams ids to on_token(id) until EOS/DONE; returns (generated, ms)."""
        self._send("G " + " ".join(str(x) for x in [max_new, *stops]))
        deadline = time.monotonic() + self.token_timeout
        while True:
            line = self._next_line(deadline, "G")
            if line.startswith("@@TOK "):
                on_token(int(line.split()[1]))
                deadline = time.monotonic() + self.token_timeout
            elif line.startswith("@@EOS"):
                continue
            elif line.startswith("@@DONE"):
                parts = line.split()
                return (int(parts[1]), float(parts[2]) if len(parts) > 2 else 0.0)
            elif line.startswith("@@ERR"):
                raise EngineError(line)

    # -- decoding -------------------------------------------------------------------
    def detokenizer(self):
        import codecs

        dec = codecs.getincrementaldecoder("utf-8")("replace")
        vocab = self.vocab

        def push(tok: int) -> str:
            piece = vocab[tok] if 0 <= tok < len(vocab) else b""
            return dec.decode(piece, final=False)

        def flush() -> str:
            return dec.decode(b"", final=True)

        return push, flush


# --------------------------------------------------------------------------------------
# Streaming text splitter: <think>/<tool_call> aware
# --------------------------------------------------------------------------------------

_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


class Splitter:
    """Turns token text into (channel, text) chunks.

    channel is 'content', 'reasoning' or 'tool' (tool is withheld from the client
    and parsed into tool_calls at the end).
    """

    def __init__(self, stops: list[str]):
        self.buf = ""
        self.pos = 0
        self.mode = "content"
        self.stops = [s for s in stops if s]
        self.stopped = False
        self.tool_chunks: list[str] = []

    def _emit_until_stop(self, text: str):
        if self.stopped or not text:
            return text, ""
        cut = len(text)
        for s in self.stops:
            i = text.find(s)
            if i >= 0 and i < cut:
                cut = i
        if cut < len(text):
            self.stopped = True
            return text[:cut], text[cut:]
        # a stop string may straddle the boundary; hold its longest suffix prefix
        hold = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(text)), 0, -1):
                if text.endswith(s[:k]):
                    hold = max(hold, k)
                    break
        if hold:
            return text[: len(text) - hold], ""
        return text, ""

    def feed(self, text: str):
        self.buf += text
        out = []
        while True:
            rest = self.buf[self.pos :]
            if self.stopped:
                self.pos = len(self.buf)
                return out

            if self.mode == "content":
                if rest.startswith(_THINK_OPEN):
                    self.pos += len(_THINK_OPEN)
                    self.mode = "reasoning"
                    continue
                if rest and _THINK_OPEN.startswith(rest):
                    return out  # partial "<thi"
                i_tool = rest.find(_TOOL_OPEN)
                i_think = rest.find(_THINK_OPEN)
                if i_think >= 0 and (i_tool < 0 or i_think < i_tool):
                    chunk, rest2 = self._emit_until_stop(rest[:i_think])
                    if chunk:
                        out.append(("content", chunk))
                    self.pos += i_think
                    continue
                if i_tool >= 0:
                    chunk, rest2 = self._emit_until_stop(rest[:i_tool])
                    if chunk:
                        out.append(("content", chunk))
                    self.pos += i_tool + len(_TOOL_OPEN)
                    self.mode = "tool"
                    self.tool_chunks.append(_TOOL_OPEN)
                    continue
                # hold back a possible partial tag / stop string
                hold = 0
                for tag in (_TOOL_OPEN, _THINK_OPEN):
                    for k in range(min(len(tag) - 1, len(rest)), 0, -1):
                        if rest.endswith(tag[:k]):
                            hold = max(hold, k)
                            break
                chunk, _ = self._emit_until_stop(rest[: len(rest) - hold] if hold else rest)
                if chunk:
                    out.append(("content", chunk))
                self.pos += len(chunk)
                return out

            if self.mode == "reasoning":
                i = rest.find(_THINK_CLOSE)
                if i < 0:
                    keep = len(_THINK_CLOSE) - 1
                    chunk, _ = self._emit_until_stop(rest[:-keep] if len(rest) > keep else "")
                    if chunk:
                        out.append(("reasoning", chunk))
                    self.pos += len(chunk)
                    return out
                chunk, _ = self._emit_until_stop(rest[:i])
                if chunk:
                    out.append(("reasoning", chunk))
                self.pos += i + len(_THINK_CLOSE)
                self.mode = "content"
                continue

            if self.mode == "tool":
                i = rest.find(_TOOL_CLOSE)
                if i < 0:
                    keep = len(_TOOL_CLOSE) - 1
                    if len(rest) > keep:
                        self.tool_chunks.append(rest[:-keep])
                        self.pos += len(rest) - keep
                    return out
                self.tool_chunks.append(rest[:i])
                self.tool_chunks.append(_TOOL_CLOSE)
                self.pos += i + len(_TOOL_CLOSE)
                self.mode = "content"
                continue

    def finish(self):
        out = []
        rest = self.buf[self.pos :]
        if rest and not self.stopped:
            if self.mode == "content":
                chunk, _ = self._emit_until_stop(rest)
                if chunk:
                    out.append(("content", chunk))
            elif self.mode == "reasoning":
                out.append(("reasoning", rest))
            else:
                self.tool_chunks.append(rest)
                if _TOOL_CLOSE not in rest:
                    self.tool_chunks.append(_TOOL_CLOSE)
        self.pos = len(self.buf)
        return out, "".join(self.tool_chunks)


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    calls = []
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S)
    if not blocks and ("<function=" in text or "<parameter=" in text):
        blocks = [text]
    for block in blocks:
        block = block.strip()
        # Qwen3-style JSON body
        try:
            obj = json.loads(block)
            if isinstance(obj, dict) and ("name" in obj or "function" in obj):
                fn = obj.get("function", obj)
                name = fn.get("name", "")
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        pass
                calls.append(_tool_call(name, args))
                continue
        except Exception:
            pass
        m = re.search(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", block, re.S)
        if not m:
            continue
        name, body = m.group(1), m.group(2)
        args: dict[str, Any] = {}
        for pm in re.finditer(r"<parameter=([^>\s]+)>\s?(.*?)\s?</parameter>", body, re.S):
            key, val = pm.group(1), pm.group(2)
            args[key] = _maybe_json(val)
        calls.append(_tool_call(name, args))
    return calls


def _maybe_json(v: str) -> Any:
    s = v.strip()
    if not s:
        return v
    if s in ("true", "false", "null") or re.fullmatch(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", s):
        try:
            return json.loads(s)
        except Exception:
            return v
    if s[0] in "{[": 
        try:
            return json.loads(s)
        except Exception:
            return v
    return v


def _tool_call(name: str, args: Any) -> dict[str, Any]:
    return {
        "id": "call_" + uuid.uuid4().hex[:12],
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


# --------------------------------------------------------------------------------------
# Request handling
# --------------------------------------------------------------------------------------


class Service:
    def __init__(self, engine: Engine, template: jinja2.Template, model_id: str, default_effort: str):
        self.engine = engine
        self.template = template
        self.model_id = model_id
        self.default_effort = default_effort
        self.request_lock = threading.Lock()
        # Prefix cache: exact token ids currently resident in the engine's KV/state,
        # so a follow-up turn only prefills what the agent appended.
        self.prefix_cache = False
        self.cache_ids: list[int] = []
        self.cache_epoch = -1

    def stop_ids(self) -> list[int]:
        if getattr(self, "_stop_ids", None) is not None:
            return self._stop_ids
        ids = []
        eos = self.engine.ready.get("eos")
        if eos and eos.lstrip("-").isdigit():
            ids.append(int(eos))
        for tok in ("<|im_end|>", "<|endoftext|>"):
            try:
                got = self.engine.tokenize(tok)
                if len(got) == 1:
                    ids.append(got[0])
            except Exception:
                pass
        self._stop_ids = sorted(set(ids))
        sys.stderr.write(f"[serve] stop ids {self._stop_ids}\n")
        return self._stop_ids

    def render(self, body: dict[str, Any]) -> str:
        messages = body.get("messages") or []
        tools = body.get("tools")
        effort = body.get("reasoning_effort") or self.default_effort
        kwargs = body.get("chat_template_kwargs") or {}
        return self.template.render(
            messages=messages,
            tools=tools,
            add_generation_prompt=True,
            reasoning_effort=effort,
            enable_thinking=kwargs.get("enable_thinking"),
            preserve_thinking=kwargs.get("preserve_thinking"),
        )

    def prepare(self, body: dict[str, Any]) -> tuple[list[int], int, list[str]]:
        ctx = self.ctx
        prompt_text = self.render(body)
        ids = self.engine.tokenize(prompt_text)
        max_new = body.get("max_completion_tokens") or body.get("max_tokens") or 1024
        max_new = max(1, min(int(max_new), ctx))
        budget = ctx - max_new
        if len(ids) > budget:
            trimmed = ids[-budget:]
            sys.stderr.write(f"[serve] prompt {len(ids)} > budget {budget}; truncating oldest tokens\n")
            ids = trimmed
        stop_strings = body.get("stop")
        if isinstance(stop_strings, str):
            stop_strings = [stop_strings]
        return ids, max_new, stop_strings or []

    def complete(self, body: dict[str, Any]):
        """Generator yielding ('content'|'reasoning'|'done', payload)."""
        with self.request_lock:
            self.engine.ensure()
            try:
                ids, max_new, stop_strings = self.prepare(body)
                stops = self.stop_ids()
                n_prompt = len(ids)
                t0 = time.monotonic()
                reused = self._resume_prefix(ids)
                if reused == 0:
                    self.engine.reset()
                self.engine.prefill(ids[reused:])

                splitter = Splitter(stop_strings)
                push, _flush = self.engine.detokenizer()
                pending: collections.deque[tuple[str, str]] = collections.deque()
                result: dict[str, Any] = {}
                emitted: list[int] = []

                def cb(tok: int) -> None:
                    emitted.append(tok)
                    for ch in splitter.feed(push(tok)):
                        pending.append(ch)

                def run() -> None:
                    try:
                        result["gen"] = self.engine.generate(max_new, stops, cb)
                    except Exception as e:  # noqa: BLE001
                        result["error"] = e

                th = threading.Thread(target=run, daemon=True)
                th.start()
                while th.is_alive() or pending:
                    while pending:
                        yield pending.popleft()
                    if th.is_alive() and not pending:
                        time.sleep(0.005)
                th.join()
                if "error" in result:
                    raise result["error"]

                final, tool_text = splitter.finish()
                for ch in final:
                    yield ch
                calls = parse_tool_calls(tool_text)
                generated = int(result.get("gen", (0, 0.0))[0])
                self._save_prefix(ids, emitted, generated, max_new)
                elapsed = (time.monotonic() - t0) * 1000.0
                if self.prefix_cache:
                    sys.stderr.write(
                        f"[serve] prompt={n_prompt} reused={reused} gen={generated} "
                        f"ms={elapsed:.0f} tools={len(calls)} stopped={splitter.stopped}\n")
                else:
                    sys.stderr.write(
                        f"[serve] prompt={n_prompt} gen={generated} ms={elapsed:.0f} "
                        f"tools={len(calls)} stopped={splitter.stopped}\n")
                yield ("done", {
                    "prompt_tokens": n_prompt,
                    "completion_tokens": generated,
                    "tool_calls": calls,
                    "ms": elapsed,
                    "reused_tokens": reused,
                })
            except Exception:
                self.cache_ids = []
                self.engine.stop()
                raise

    # -- prefix cache -------------------------------------------------------------
    def _resume_prefix(self, ids: list[int]) -> int:
        """Return how many leading ids are already resident in the engine state."""
        if not self.prefix_cache:
            self.cache_ids = []
            return 0
        if self.cache_epoch != self.engine.epoch or not self.cache_ids:
            self.cache_ids = []
            self.cache_epoch = self.engine.epoch
            return 0
        n = min(len(ids), len(self.cache_ids))
        i = 0
        while i < n and ids[i] == self.cache_ids[i]:
            i += 1
        # Only a full-prefix hit is resumable; anything else needs a clean reset.
        return i if i == len(self.cache_ids) and i < len(ids) else 0

    def _save_prefix(self, ids: list[int], emitted: list[int], generated: int, max_new: int) -> None:
        """State after generation = prompt + emitted tokens, minus the last one when
        generation stopped at the token budget (that token was never fed back)."""
        if not self.prefix_cache:
            self.cache_ids = []
            return
        fed = emitted if generated < max_new else emitted[:-1]
        self.cache_ids = list(ids) + fed
        self.cache_epoch = self.engine.epoch


# --------------------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    service: Service
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("[http] " + (fmt % args) + "\n")

    def _json(self, code: int, obj: Any) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        return json.loads(raw or b"{}")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self._json(200, {
                "object": "list",
                "data": [{"id": self.service.model_id, "object": "model",
                          "created": int(time.time()), "owned_by": "arc-engine"}],
            })
        elif self.path.rstrip("/") in ("/health", "/healthz"):
            self._json(200, {"status": "ok", "engine": "ready" if self.service.engine.alive() else "down"})
        else:
            self._json(404, {"error": {"message": "not found", "type": "not_found"}})

    def do_POST(self) -> None:  # noqa: N802
        self._headers_sent = False
        path = self.path.rstrip("/")
        try:
            body = self._read_body()
        except Exception as e:  # noqa: BLE001
            self._json(400, {"error": {"message": f"bad json: {e}"}})
            return

        if path in ("/v1/chat/completions", "/chat/completions"):
            self._chat(body)
        elif path in ("/v1/completions", "/completions"):
            self._completion(body)
        else:
            self._json(404, {"error": {"message": "not found", "type": "not_found"}})

    # -- chat -------------------------------------------------------------------
    def _chat(self, body: dict[str, Any]) -> None:
        model = body.get("model") or self.service.model_id
        stream = bool(body.get("stream"))
        try:
            if stream:
                self._stream_chat(body, model)
            else:
                self._block_chat(body, model)
        except Exception as e:  # noqa: BLE001
            if not self._headers_sent:
                self._json(500, {"error": {"message": str(e), "type": "engine_error"}})
            else:
                sys.stderr.write(f"[serve] stream aborted: {e}\n")

    def _block_chat(self, body: dict[str, Any], model: str) -> None:
        content: list[str] = []
        reasoning: list[str] = []
        done: dict[str, Any] = {}
        for channel, payload in self.service.complete(body):
            if channel == "done":
                done = payload
            elif channel == "content":
                content.append(payload)
            elif channel == "reasoning":
                reasoning.append(payload)
        text = "".join(content)
        calls = done.get("tool_calls") or []
        message: dict[str, Any] = {"role": "assistant",
                                   "content": text if text or not calls else None}
        if reasoning:
            message["reasoning_content"] = "".join(reasoning)
        if calls:
            message["tool_calls"] = calls
        self._json(200, {
            "id": "chatcmpl-" + uuid.uuid4().hex[:24],
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if calls else "stop",
            }],
            "usage": {
                "prompt_tokens": done.get("prompt_tokens", 0),
                "completion_tokens": done.get("completion_tokens", 0),
                "total_tokens": done.get("prompt_tokens", 0) + done.get("completion_tokens", 0),
            },
        })

    def _stream_chat(self, body: dict[str, Any], model: str) -> None:
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self._headers_sent = True

        def send(delta: dict[str, Any], finish: str | None = None) -> None:
            chunk = {
                "id": cid, "object": "chat.completion.chunk", "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            self.wfile.write(("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode())
            self.wfile.flush()

        send({"role": "assistant"})
        last: dict[str, Any] = {}
        for channel, payload in self.service.complete(body):
            if channel == "done":
                last = payload
                break
            if channel == "content":
                send({"content": payload})
            elif channel == "reasoning":
                send({"reasoning_content": payload})
        calls = last.get("tool_calls") or []
        if calls:
            send({"tool_calls": [{"index": i, **c} for i, c in enumerate(calls)]})
        send({}, "tool_calls" if calls else "stop")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    # -- legacy completions -----------------------------------------------------
    def _completion(self, body: dict[str, Any]) -> None:
        prompt = body.get("prompt", "")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        # bypass the chat template: feed the text directly
        with self.service.request_lock:
            self.service.engine.ensure()
            self.service.cache_ids = []
            ids = self.service.engine.tokenize(prompt)
            max_new = int(body.get("max_tokens") or 256)
            stops = self.service.stop_ids()
            self.service.engine.reset()
            self.service.engine.prefill(ids)
            push, _flush = self.service.engine.detokenizer()
            out: list[str] = []

            def cb(tok: int):
                out.append(push(tok))

            gen, _ms = self.service.engine.generate(max_new, stops, cb)
        self._json(200, {
            "id": "cmpl-" + uuid.uuid4().hex[:24],
            "object": "text_completion",
            "created": int(time.time()),
            "model": body.get("model") or self.service.model_id,
            "choices": [{"index": 0, "text": "".join(out), "finish_reason": "stop"}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": gen,
                      "total_tokens": len(ids) + gen},
        })


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ple", default="")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--kv", default="q8_0", choices=["f16", "q8_0"])
    ap.add_argument("--mtp", type=int, default=1)
    ap.add_argument("--cards", default="0")
    ap.add_argument("--model-id", default="qwen4-35b-a3b")
    ap.add_argument("--effort", default="off", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--prepare-timeout", type=float, default=1800.0)
    ap.add_argument("--token-timeout", type=float, default=600.0)
    ap.add_argument("--engine-arg", action="append", default=[])
    ap.add_argument("--prefix-cache", action="store_true",
                    help="reuse the KV prefix between turns of the same conversation")
    args = ap.parse_args()

    meta = read_gguf_meta(args.model, {"tokenizer.chat_template", "general.architecture", "general.name"})
    template_src = meta.get("tokenizer.chat_template")
    if not template_src:
        sys.stderr.write("[serve] ERROR: no tokenizer.chat_template in the GGUF\n")
        return 2
    template = build_template(template_src)
    sys.stderr.write(f"[serve] arch={meta.get('general.architecture')} name={meta.get('general.name')}\n")

    argv = [args.engine, "--model", args.model,
            "--cards", args.cards, "--ctx", str(args.ctx),
            "--kv", args.kv, "--mtp", str(args.mtp), "--serve"]
    if args.ple:
        argv += ["--ple", args.ple]
    argv += args.engine_arg

    engine = Engine(argv, args.prepare_timeout, args.token_timeout)
    service = Service(engine, template, args.model_id, args.effort)
    service.ctx = args.ctx
    service.prefix_cache = args.prefix_cache

    Handler.service = service
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    sys.stderr.write(f"[serve] listening on http://{args.host}:{args.port}/v1\n")

    def shutdown(signum, _frame):
        sys.stderr.write(f"[serve] signal {signum}, stopping\n")
        engine.stop()
        httpd.shutdown()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    try:
        httpd.serve_forever()
    finally:
        engine.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
