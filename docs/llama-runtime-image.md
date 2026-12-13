# Runtime image and remote deploy

The tuned stack (IQ-MMQ patch + coopmat on Alchemist) ships as a **586 MB
runtime image**, `arc-llama:<stack>-<sha>`. It contains `llama-server`,
`llama-bench`, the shared libraries and their soname links — nothing else:
shaders are compiled into the binary at build time, so oneAPI, glslc, Level
Zero and the host build tree are all absent. Only Mesa/ANV (the DG2 driver),
`libvulkan1`, `libgomp1` and `curl` (health check) are installed on top of
`ubuntu:26.04`.

Models stay outside the image: 24.9 GB for the Qwen4-35B-A3B IQ2_S build plus
its n-gram/PLE table.

## Package

```bash
scripts/package-image.sh                       # arc-llama:iqmmq-coop-7ae664d25
scripts/package-image.sh --push host/name:tag  # build, tag, push
scripts/package-image.sh --context /tmp/ctx    # context only, for a remote build
```

`--context` is how the remote host gets the image without a multi-GB
`docker save`: the context is 69 MB (25 MB as a tarball), the remote builds the
same image itself.

## Deploy (any box with a DG2 + Mesa)

```bash
scp docker/compose.gpu.yml host:/opt/arc-llama/docker-compose.yml
# .env: ARC_MODELS_DIR, ARC_DEVICE (Vulkan1), ARC_IMAGE
cd /opt/arc-llama && docker compose up -d
```

`docker/compose.gpu.yml` carries the exact measured flags: 256K context
(`-ub/-b 1024`), KV `q8_0`, `-fa on`, one slot, `--ple <ngram table>`,
`ngram-simple`/8, `--poll 50`, plus the gateway on 18080 in front of
llama-server on 18081. Context, KV type, ub and spec are env-overridable
(`ARC_CTX`, `ARC_KV`, `ARC_UB`, `ARC_SPEC`, `ARC_SPEC_N`); 192K at `-ub 2048`
is the zero-prefill-cost alternative, 288–320K needs `-ub 512`/`256` and loses
20–30% prefill (profile table in `llama-perf-summary.md`).
Both bind loopback, `network_mode: host`, one `--device /dev/dri` and the
`render`/`video` group ids.

The model directory needs the second shard name to exist, because llama.cpp
discovers it from the first shard's filename; in the GSQ build that file *is*
the PLE table:

```bash
ln -s ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf \
      Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf
```

## Deployed: `naj-arc-edelweiss`

| | |
|---|---|
| host | `edelweiss.freeddns.org:2223` (Ubuntu 24.04, kernel 7.1.5, DG2 A770M + Iris Xe) |
| image | `arc-llama:iqmmq-coop-7ae664d25` (586 MB, also `:latest`), `arc-gateway:local` (13.5 MB) |
| files | `/opt/arc-llama/docker-compose.yml`, `.env`, `models/qwen4-gsq/` (24.9 GB, rsync, 34 min at 11.5 MB/s) |
| containers | `arc-llama` (healthy), `arc-gateway` — `restart: unless-stopped`, loopback 18081/18080 |
| host Mesa | 25.2.8, irrelevant: the container brings its own Mesa and reports `matrix cores: KHR_coopmat` |

Verification on the remote (through the gateway, over an SSH tunnel):

| metric | local A770M | remote A770M |
|---|---|---|
| `llama-bench` pp512 | 635.6 | 613.3 ± 16 |
| `llama-bench` tg32 | 30.57 | 27.63 ± 0.52 |
| prefill, 3.2k-token code task | 640 | **644.5** |
| decode, copy task | 70.7 | 67.9 |
| decode, prose | 29.8 | 26.5 |
| output md5 (copy / prose) | `33a8fd8177` / `bce862e9fd` | identical |

Identical md5 means the IQ-MMQ + coopmat path produces the same greedy tokens
on the second card, so the deployment is numerically the same stack. The
remote box is a busy general host (load ~2.3, 62 GB RAM mostly in use), which
explains the 3–10 % lower decode.

## Caveats

- Rebuilding the image is required after every llama.cpp change; the image is
  versioned by the llama.cpp commit, not by `arc-engine`.
- Nothing is pushed to a registry yet (`--push` exists, no target configured).
  The remote builds from the 25 MB context instead.
- The container runs as root so it can read the 0600 model files; switch to
  `USER 1000:1000` once the model directory is owned by the runtime uid.
- The model transfer is out-of-band: rsync over SSH at ~11.5 MB/s, 35 minutes
  for 24.9 GB.

## opencode on the remote box

Two ways to use it, both verified here:

**1. The host's normal `opencode` (this is what you want day to day).**
`/root/.config/opencode/opencode.jsonc` now carries the `arc` provider next to
the existing deepseek default:

```jsonc
"providers": {
  "arc": {
    "name": "Arc A770M (llama.cpp, naj-arc)",
    "package": "@opencode/ai/providers/openai-compatible",
    "settings": { "baseURL": "http://127.0.0.1:18080/v1" },
    "models": { "qwen4-35b-a3b": { ... } }
  }
}
```

```bash
ssh naj-arc-edelweiss
cd /tmp/arctest
opencode models | grep arc          # arc/qwen4-35b-a3b
opencode run --model arc/qwen4-35b-a3b "Read hello.txt and reply with its exact contents."
```

The host ran opencode **v2.0.26**; it was replaced with v2.5.1 (the workstation
build) and the old binary kept at `opencode-v2.0.26.bak`, config backed up as
`opencode.jsonc.bak-<ts>`.

**`opencode models` lists what the background service knows, not what the
config in front of you says.** A new provider therefore appears only after
`opencode service restart` (or run the CLI with `--standalone`, which reads the
config directly). This is why adding the provider alone showed nothing until
the service was restarted.

**2. Isolated copy (no changes to the host config).** `/usr/local/bin/qwen`
runs the same binary with its own config dir and data dir:

- config `/root/.config/opencode-arc/opencode/opencode.jsonc` (`baseURL` same)
- data `/root/.local/share/opencode-arc`
- wrapper adds `--standalone`, so it never touches the background service

```bash
qwen "Read hello.txt and reply with its exact contents."
qwen -c "How many lines did you read?"        # follow-up in the same session
```

`--standalone` is also the workaround for the failure mode `Location not found:
<cwd>`: that error comes from the background service, which rejects directories
it never registered.

Measured on the remote (A770M, decode 27 t/s):

| run | wall | prompt |
|---|---|---|
| new session, cold llama cache (after `docker restart arc-llama`) | 49.6 s | 5 122 tok, 8.6 s prefill = 594 t/s |
| new session, warm prefix — default config and `qwen` | **2.3–4.0 s** | 5 122 tok, prefix cache hit |
| follow-up in the session | 1.0–1.4 s | 43 tok |
| edit task (3 doc comments in a Go file) | 27.3 s | tool calls + validation, correct output |

The remote prompt is **5 122 tokens against 10 126 on the workstation**, because
the workstation's `~/.config/opencode` carries the skills/plugins that add to
the system prompt; the remote config holds only the provider block. The
workstation "first turn 21–27 s" figures were taken right after a server
restart; with a warm server a new session there is 2.7 s and a follow-up 1.0 s,
the same shape as the remote.

### Where the model actually runs

The model runs **on naj-arc** in the `arc-llama` container, so opencode there
talks to `127.0.0.1:18080`. The workstation cannot be reached from naj-arc
directly: the workstation is behind NAT and its llama-server binds loopback
only. To serve naj-arc's opencode from the workstation instead, the workstation
must open a reverse tunnel and the remote `baseURL` must point at it:

```bash
# on the workstation
ssh -N -R 127.0.0.1:19080:127.0.0.1:18080 naj-arc-edelweiss
# in naj-arc opencode.jsonc
"baseURL": "http://127.0.0.1:19080/v1"
```

That tunnel dies with the SSH session (use `autossh`/systemd if it must
survive), which is why running the model on naj-arc is the default.
