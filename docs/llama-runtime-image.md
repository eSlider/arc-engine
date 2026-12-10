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

`docker/compose.gpu.yml` carries the exact measured flags: 128K, KV `q8_0`,
`-fa on`, `-ub/-b 2048`, one slot, `--ple <ngram table>`, `ngram-simple`/8,
`--poll 50`, plus the gateway on 18080 in front of llama-server on 18081.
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

## opencode2 on the remote box

opencode needs no install there: the workstation binary (v2.5.1) is copied to
`/root/.opencode/bin/opencode-arc`, with its own config so the host's existing
opencode setup is untouched:

- config `/root/.config/opencode-arc/opencode/opencode.jsonc` — same `arc`
  provider block as the workstation, `baseURL http://127.0.0.1:18080/v1`
- data `/root/.local/share/opencode-arc`
- wrapper `/usr/local/bin/qwen` — runs `opencode-arc --standalone run --model
  arc/qwen4-35b-a3b`, or passes a subcommand through (`qwen session`, `qwen -c`)

`--standalone` is mandatory: without it the CLI attaches to a background
opencode service, which answers `Location not found: <cwd>` for directories it
never registered. The wrapper sets it.

```bash
ssh naj-arc-edelweiss
cd /tmp/arctest && qwen "Read hello.txt and reply with its exact contents."
qwen -c "How many lines did you read?"        # follow-up in the same session
```

Measured on the remote (A770M, llama-server on 18081, decode 27 t/s):

| run | wall | prompt | notes |
|---|---|---|---|
| new session, cold llama cache | 49.6 s | 5 122 tok, 8.6 s prefill (594 t/s) | first run after `docker restart arc-llama` |
| new session, warm prefix | 3.2–4.0 s | 5 122 tok, prefix cache hit | three runs, identical answer |
| follow-up in the session | 1.0–1.4 s | 43 tok | |
| edit task (3 doc comments in a Go file) | 27.3 s | 5 1xx tok | tool calls + validation, correct output |

The remote prompt is **5 122 tokens against 10 126 on the workstation**, because
the workstation's `~/.config/opencode` carries the skills/plugins that add to
the system prompt; the remote config dir holds only the provider block. Note
also that the workstation "first turn 21–27 s" figures were taken right after a
server restart; with a warm server a new session there is 2.7 s and a follow-up
1.0 s, i.e. the same shape as the remote.
