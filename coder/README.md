# Lab: NVIDIA on-prem coding agent, powered by Nemotron on Modal

Goal: an OpenAI-compatible endpoint serving an NVIDIA model (Nemotron 3) that is good enough
to drive a coding agent specialized in deploying AI on on-prem NVIDIA hardware
(CUDA, TensorRT-LLM, Dynamo, NIM, GPU/Network Operator, InfiniBand/NCCL). The same container
runs on Modal for the lab, then on your own servers.

```
 Hermes / OpenCode / Aider            NVIDIA docs MCP (CUDA, Dynamo, AIPerf, Guardrails)
            |  OpenAI API + tool calls          ^
            v                                   |
   Modal  ── vLLM 0.28 ── Nemotron 3 Super / Ultra (NVFP4, prefix cache)
            |
   on-prem ── same vLLM image (docker compose) ── then Kubernetes + Dynamo + InfiniBand
```

## Contents

0. [The files](#0-the-files)
1. [Choosing where to run the model](#1-choosing-where-to-run-the-model)
2. [Prerequisites (one-time)](#2-prerequisites-one-time)
3. [Deploying the endpoint](#3-deploying-the-endpoint)
4. [Testing the endpoint](#4-testing-the-endpoint)
5. [Stopping, monitoring, and controlling cost](#5-stopping-monitoring-and-controlling-cost)
6. [Connecting the coding agent](#6-connecting-the-coding-agent)
7. [NVIDIA MCP servers and skills](#7-nvidia-mcp-servers-and-skills)
8. [Multi-node InfiniBand / RDMA](#8-multi-node-infiniband--rdma)
9. [Moving on-prem](#9-moving-on-prem)
10. [Troubleshooting](#10-troubleshooting)
11. [Advanced directions](#11-advanced-directions)

---

## 0. The files

| File | Type | How to run it | Role |
|---|---|---|---|
| [serve.py](serve.py) | Modal app | `modal deploy coder/serve.py` | vLLM endpoint, 5 tiers (`CODER_TIER`) |
| [auth.py](auth.py) | vLLM middleware | loaded by `serve.py`, `serve_cluster.py` and the compose file | The API key on every route, not only `/v1/*` |
| [client.py](client.py) | **local Python script** | `python coder/client.py` (**not** `modal run`) | Test: health, tool call, code answer, throughput |
| [load_test.py](load_test.py) | **local Python script** | `python coder/load_test.py` | Load test: how many agent sessions one GPU serves at once (section 4.4) |
| [ib_bench.py](ib_bench.py) | Modal app | `modal run coder/ib_bench.py` | 2-node NCCL all-reduce benchmark over RDMA/InfiniBand |
| [serve_cluster.py](serve_cluster.py) | Modal app | `modal deploy coder/serve_cluster.py` | Ultra BF16 on 2 nodes × 8 H200 over RDMA (experimental) |
| [hermes/config.yaml](hermes/config.yaml) | Hermes Agent profile | copied into a Hermes profile | Free NVIDIA API by default, Modal and on-prem endpoints, NVIDIA MCP (section 6.0) |
| [opencode.json](opencode.json) + [AGENTS.md](AGENTS.md) | agent config | copied into your project | Free NVIDIA API by default, Modal model as an option + NVIDIA MCP + on-prem specialist prompt |
| [onprem/docker-compose.yml](onprem/docker-compose.yml) | Docker | `docker compose -f ... up -d` | The same server on your machine |
| [../.mcp.json](../.mcp.json) | Claude Code config | automatic in this repo | NVIDIA MCP for Claude Code |

Simple rule: a file that contains `app = modal.App(...)` is run with `modal ...`;
`client.py` does not contain one, so it is run with `python`.

## 1. Choosing where to run the model

Modal prices as of October 2026, billed per second, nothing when no container is running
(Starter plan: $30 of free credit per month).

| Option | Model | GPU | Active cost | When |
|---|---|---|---|---|
| **build.nvidia.com (recommended for daily use)** | `nvidia/nemotron-3.5-super-vl-120b-a12b`, `nvidia/nemotron-3.5-lightning-30b-a3b` | none | free (quota, rate-limited) | Day-to-day coding in the IDE. Tested with tool calls: 0.4 s / 64 tok/s and 0.2 s / 98 tok/s. Ultra is also available there, but with ~200 s of waiting before the first token |
| `supervl-rtx` (default) | Nemotron 3.5 Super-VL 120B-A12B NVFP4, text only | 1× RTX PRO 6000 96 GB | ~$3.03/h | Up to 16 agent sessions at once with a 256k context (measured, 4.4); permissive OpenMDW licence, the model for on-prem sites (9.4) |
| `super-rtx` | Nemotron 3 Super 120B-A12B NVFP4 | 1× RTX PRO 6000 96 GB | ~$3.03/h | The previous default: 1 to 8 sessions, 256k context |
| `devstral-rtx` | Mistral Devstral Small 2 24B (FP8) | 1× RTX PRO 6000 96 GB | ~$3.03/h | French model, Apache 2.0, 128k context |
| `super-b200` | same | 1× B200 180 GB | ~$6.25/h | Faster, several agents in parallel |
| `ultra-b200` | Nemotron 3 Ultra 550B-A55B NVFP4 | 4× B200 | ~$25/h | Hard tasks: SWE-bench Verified ~70% versus ~60% for Super |
| `serve_cluster.py` | Ultra BF16 | 2 × 8 H200 over RDMA | ~$73/h | Multi-node InfiniBand rehearsal, not for daily use |

What a session costs: the container stays warm for 5 min after the last request
(`SCALEDOWN_WINDOW`), then shuts down. 2 h of work on `supervl-rtx` ≈ 2 h 05 min billed ≈ $6.3,
plus ~$0.15 per cold start. Keep Modal for the lab (on-prem, InfiniBand, model testing)
and the free API for day-to-day coding.

Consumer pre-Blackwell cards such as a GTX 1080 Ti (11 GB, Pascal) cannot serve these models:
no NVFP4/FP8 support and far too little memory. Such a card is still useful for learning CUDA,
Nsight and compute-sanitizer locally.

## 2. Prerequisites (one-time)

Commands are given for bash (WSL, Linux, macOS). The PowerShell equivalent is shown below
when the syntax differs.

### 2.1 Local tools

```bash
cd nvidia-coding-agent-lab          # or the path to your clone
python3 -m venv venv && source venv/bin/activate
pip install -U -r requirements.txt  # modal>=1.6.2, openai>=1.0
modal --version                     # must print 1.6.2 or later
```

`modal>=1.6.2` is required for `ib_bench.py` and `serve_cluster.py` (`modal.clustered`,
`modal.Cluster`).

### 2.2 Modal account

```bash
modal setup            # opens the browser, saves the token in ~/.modal.toml
modal profile current  # shows your workspace
```

### 2.3 Modal secrets

Two secrets. The key names must be exact.

**Hugging Face token** (to download the weights; create a "read" token at
huggingface.co/settings/tokens):

```bash
modal secret create huggingface-secret HF_TOKEN=hf_xxx
```

**Endpoint API key**: every client will have to send it as `Authorization: Bearer ...`.
Generate it **and keep it**: Modal does not let you read back a secret's value.

```bash
export NEMOTRON_API_KEY=$(openssl rand -hex 32)
echo "$NEMOTRON_API_KEY"                      # keep it (password manager, .env)
modal secret create nemotron-api-key NEMOTRON_API_KEY=$NEMOTRON_API_KEY
```

PowerShell:

```powershell
# Cryptographic random bytes (Get-Random is not meant for keys); works in PowerShell 5.1 and 7
$bytes = [byte[]]::new(32); [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
$env:NEMOTRON_API_KEY = -join ($bytes | ForEach-Object { '{0:x2}' -f $_ })
$env:NEMOTRON_API_KEY
modal secret create nemotron-api-key NEMOTRON_API_KEY=$env:NEMOTRON_API_KEY
```

Lost the key or need to rotate it: recreate it with `--force`, then redeploy (containers read the
secret at startup):

```bash
export NEMOTRON_API_KEY=$(openssl rand -hex 32)   # keep it again: it cannot be read back
modal secret create --force nemotron-api-key NEMOTRON_API_KEY=$NEMOTRON_API_KEY
```

Check: `modal secret list` must show `huggingface-secret` and `nemotron-api-key`.

### 2.4 Local .env file (optional but handy)

Add to `.env` (ignored by git):

```bash
NEMOTRON_API_KEY=<your key>
CODER_URL=<the URL printed at deployment, step 3>
```

then, in every new terminal: `set -a; source .env; set +a`.

## 3. Deploying the endpoint

### 3.1 Default tier (supervl-rtx)

```bash
modal deploy coder/serve.py
```

What happens:

1. Modal builds the `vllm/vllm-openai:v0.32.0-ubuntu2404` image (≈ 2 min the first time,
   instant afterwards thanks to the cache).
2. The `nemotron-coder-supervl-rtx` app is created, **no GPU starts yet**
   (`MIN_CONTAINERS = 0`).
3. The output prints the server URL, of the form:

   ```
   https://<workspace>--nemotron-coder-supervl-rtx-server.us-west.modal.direct
   ```

   Copy it: this is your `CODER_URL` (without `/v1` at the end). It is also visible at
   https://modal.com/apps, in the app.

### 3.2 Other tiers

The tier is read **at deploy time**; each tier is a separate Modal app
(`nemotron-coder-<tier>`) with its own URL, so they can coexist.

```bash
CODER_TIER=supervl-rtx modal deploy coder/serve.py    # Nemotron 3.5 Super-VL, vLLM 0.32
CODER_TIER=devstral-rtx modal deploy coder/serve.py   # Mistral Devstral Small 2, vLLM 0.32
CODER_TIER=super-b200 modal deploy coder/serve.py
CODER_TIER=ultra-b200 modal deploy coder/serve.py
```

PowerShell (the variable persists in the session: clear it afterwards):

```powershell
$env:CODER_TIER = "super-b200"; modal deploy coder/serve.py
Remove-Item Env:CODER_TIER
```

An unknown name stops immediately with
`CODER_TIER='x': choose one of super-rtx, supervl-rtx, devstral-rtx, super-b200, ultra-b200`.

`supervl-rtx` serves text only (`--language-model-only`): without the vision encoder, one
RTX PRO 6000 keeps room for a 256k context. With images, the
[vLLM recipe](https://recipes.vllm.ai/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4?hardware=rtx_pro_6000)
for this card allows 16,384 tokens, too short for an agent that sends ~20k tokens per turn;
for images, use a bigger GPU (H200, B200). `devstral-rtx` is the French alternative: a 24B dense
model under Apache 2.0, with Mistral's own tool-call format, so no reasoning parser.

### 3.3 The first start (cold start)

The GPU only starts on the first request. The first time:

| Step | supervl-rtx / super-rtx / super-b200 | ultra-b200 |
|---|---|---|
| Downloading the weights into the `huggingface-cache` volume | ~70-75 GB, 5 to 15 min | ~330 GB, 15 to 40 min |
| Loading + torch compilation + CUDA graphs | 2 to 5 min (`supervl-rtx` with the weights cached: 4 min 30 s to the first answer, measured) | 5 to 10 min |
| Subsequent starts (weights and compilation cached) | 2 to 4 min | 5 to 10 min |

During this time the URL answers `503 {"error":"no upstreams available"}`: this is normal.
`startup_timeout` is 40 min for the Super tiers and 75 min for `ultra-b200` (its first start can
take up to 50 min). To follow the startup: `modal app logs -f nemotron-coder-supervl-rtx`.

To keep the download off the GPU bill, fill the cache first on a CPU container (pinned revision,
same volume):

```bash
modal run coder/serve.py::download_weights                          # supervl-rtx, ~75 GB
CODER_TIER=super-rtx modal run coder/serve.py::download_weights     # super-rtx / super-b200
CODER_TIER=devstral-rtx modal run coder/serve.py::download_weights  # ~52 GB (two weight formats)
CODER_TIER=ultra-b200 modal run coder/serve.py::download_weights    # ~330 GB
```

On Windows with Git Bash, give the path as `D:/.../coder/serve.py::download_weights`: the
`::` suffix stops Git Bash from converting `/d/...` paths.

Every start is then a load-only start.

### 3.4 Useful settings in serve.py

| Constant | Default | Effect |
|---|---|---|
| `MIN_CONTAINERS` | `0` | `1` = GPU on 24/7 (billed continuously), no more cold starts |
| `SCALEDOWN_WINDOW` | `5 * MINUTES` | How long the GPU stays warm after the last request |
| `max_containers` | `1` | Caps the bill: a single replica |
| `CODER_MTP` (deploy-time variable) | `0` | MTP speculative decoding. It crashes vLLM 0.28 on `super-rtx` (section 10.1); on `supervl-rtx` (vLLM 0.32) it runs and makes one session 60% faster, but slows first tokens with 8 sessions or more (4.4). `CODER_MTP=1 modal deploy coder/serve.py` for a single-user endpoint |
| `CODER_PROXY_AUTH` (deploy-time variable) | `0` | `1` = Modal's proxy also requires a proxy token (`Modal-Key`/`Modal-Secret` headers), so requests without one never start a GPU. `client.py` reads `MODAL_KEY`/`MODAL_SECRET`; Hermes sends them with `extra_headers` (section 6.0); OpenCode can send them with provider `headers`. Clients that only send a bearer key need `0` |
| `TIERS[...]["revision"]` | pinned commits | Hugging Face commit of each checkpoint: `--trust-remote-code` only runs reviewed code. Update it deliberately |
| `TIERS[...]["args"]` | official recipes | vLLM flags (context, `--max-num-seqs`, MTP...), from the [vLLM recipe](https://recipes.vllm.ai/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4) for RTX Pro 6000; `supervl-rtx` trades the recipe's 16k multimodal context for 256k text only |
| `TIERS[...]["image"]` | v0.28 / v0.32 | vLLM image per tier: the Nemotron 3 tiers stay on the tested v0.28.0; Nemotron 3.5 needs v0.31 or newer |
| `TIERS[...]["family"]` | `nemotron` / `mistral` | Picks the parsers: Nemotron's reasoning and `qwen3_coder` tool calls, or Devstral's `mistral` tool calls |

**Security.** vLLM's own key check covers `/v1/*` only; other routes (`/invocations`, a chat
route, `/tokenize`, `/metrics`...) answer anyone ([vLLM security](https://docs.vllm.ai/en/latest/usage/security/)).
`coder/auth.py` is therefore loaded with `--middleware` and requires the key on every route except
`/health`. With the default `CODER_PROXY_AUTH=0`, any request that reaches the URL still starts the
GPU before the key is checked, so keep the URL private or use `CODER_PROXY_AUTH=1`.

After any change: `modal deploy coder/serve.py` again (same URL).

## 4. Testing the endpoint

### 4.1 With the local script (normal method)

`client.py` is a Python script that runs **on your machine** and calls the URL. It is **not**
run with `modal run` (otherwise: `module 'client' has no attribute 'app'`).

```bash
export CODER_URL=https://<workspace>--nemotron-coder-supervl-rtx-server.us-west.modal.direct
export NEMOTRON_API_KEY=<your key>
python coder/client.py
```

PowerShell:

```powershell
$env:CODER_URL = "https://<workspace>--nemotron-coder-supervl-rtx-server.us-west.modal.direct"
$env:NEMOTRON_API_KEY = "<your key>"
python coder/client.py
```

Flow and expected output:

```
server starting (503), retrying in 15 s...      <- repeated during the cold start
OK   server up, model nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4
OK   tool calling: run_shell({'command': 'nvidia-smi'})
__global__ void add(const float* a, ...)        <- the streamed answer
TTFT 0.7 s, 88 chunks/s
```

The answer goes to standard output, everything else (waiting, tests, reasoning, throughput,
warnings) goes to standard error. Redirecting with `>` therefore gives a file that contains
only the answer, while the messages stay visible in the terminal.

Options:

```bash
python coder/client.py "Write a NIM Dockerfile for an air-gapped cluster."     # your prompt
python coder/client.py "Explain NCCL_IB_HCA." --think                          # with reasoning
python coder/client.py "..." --max-tokens 32768                                 # longer answer
python coder/client.py --model nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4  # force the id
python coder/client.py "Docs for an InfiniBand cluster for a SOC, diagrams in Mermaid." > cyber.md
```

Answer length: 16,384 tokens by default (32,768 with `--think`, because reasoning counts
against the budget). If the answer is cut off, the client prints
`WARN answer cut at max_tokens=...`: run it again with a larger `--max-tokens`. The model
does not produce images: ask for diagrams in **Mermaid** (rendered by GitHub, VS Code,
draw.io) or in ASCII.

`CODER_MTP` only affects deployment (`modal deploy`), not the client.

The same script also tests the free NVIDIA API or an on-prem server:

```bash
CODER_URL=https://integrate.api.nvidia.com NEMOTRON_API_KEY=$NVIDIA_API_KEY \
  python coder/client.py --model nvidia/nemotron-3.5-super-vl-120b-a12b
CODER_URL=http://localhost:8000 python coder/client.py
```

### 4.2 With the Modal entrypoint (alternative)

```bash
modal run coder/serve.py
```

This starts a **temporary copy** of the server (`-dev` suffix), independent of the deployed
app, with its own cold start, then runs the same tests. Use it to test a change before
deploying it; to test the already deployed app, use 4.1.

### 4.3 With curl

```bash
curl -i $CODER_URL/health                                   # 200 without a key
curl $CODER_URL/v1/models -H "Authorization: Bearer $NEMOTRON_API_KEY"
curl $CODER_URL/v1/chat/completions \
  -H "Authorization: Bearer $NEMOTRON_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
       "messages":[{"role":"user","content":"Hello"}],
       "max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
curl -i $CODER_URL/v1/models                                # must answer 401 (no key)
curl -i -X POST $CODER_URL/invocations                      # 401 too: coder/auth.py covers every route
curl -i $CODER_URL/metrics                                  # 401
```

With reasoning enabled (`"enable_thinking": true`, the model's default), the reasoning arrives
in `reasoning_content` and the answer in `content`.

### 4.4 Load test: how many sessions per GPU

`load_test.py` answers the sizing question: how many coding agents can work on one GPU at the
same time and still feel fast. Each simulated session replays agent turns back to back, like
Hermes does: a ~20k-token shared prefix (system prompt and tools), the session's own ~2k-token
history, a new question, and a 300-token streamed answer. The prefix repeats every turn, so the
prefix cache works as it does with a real agent.

```bash
export CODER_URL=https://<workspace>--nemotron-coder-supervl-rtx-server.us-west.modal.direct
export NEMOTRON_API_KEY=<your key>
python coder/load_test.py                                   # 1, 2, 4, 8, 16 sessions, 60 s each
python coder/load_test.py --levels 1 8 16 --duration 90 --json results.json
```

Per level it prints the time to first token (median and 95th percentile), the speed one session
sees, and the GPU's total output tokens/s, then the largest level within the targets (by
default: 95th-percentile TTFT under 5 s and at least 20 tokens/s per session, no errors). A
session is an agent working without pause; developers read and type between turns, so one
session at full load stands for more than one developer. It costs one GPU for the run: about
6 minutes of load on top of the cold start with the defaults.

Measured on 2026-12-09, `supervl-rtx` (1× RTX PRO 6000, vLLM 0.32, text only, MTP off,
`--max-num-seqs 16`), ~21,700-token prompts, 300-token answers, 60 s per level:

| Sessions | Requests | Errors | TTFT p50 | TTFT p95 | Speed per session | GPU total |
|---|---|---|---|---|---|---|
| 1 | 15 | 0 | 1.0 s | 2.2 s | 93 tok/s | 69 tok/s |
| 2 | 24 | 0 | 1.2 s | 2.5 s | 79 tok/s | 116 tok/s |
| 4 | 40 | 0 | 1.3 s | 1.6 s | 64 tok/s | 199 tok/s |
| 8 | 65 | 0 | 1.3 s | 1.9 s | 49 tok/s | 313 tok/s |
| 16 | 98 | 0 | 1.7 s | 2.9 s | 35 tok/s | 445 tok/s |

All five levels meet the targets: one card serves 16 agents working without pause, each still
answering at 35 tokens/s, faster than anyone reads. vLLM reported room for 3.2 million tokens
of KV cache (12 full 256k contexts at once), so 16 is the `--max-num-seqs` cap, not the memory
limit; raise it and run the test again to find the real ceiling. "GPU total" counts output
tokens over the whole run, waits included, so at one session it is lower than the session's
own speed.

Same test on `devstral-rtx` (Devstral Small 2, vLLM 0.32, 45 s per level):

| Sessions | Requests | Errors | TTFT p50 | TTFT p95 | Speed per session | GPU total |
|---|---|---|---|---|---|---|
| 1 | 7 | 0 | 1.1 s | 1.2 s | 51 tok/s | 43 tok/s |
| 4 | 24 | 0 | 1.3 s | 2.2 s | 49 tok/s | 157 tok/s |
| 16 | 72 | 0 | 1.8 s | 4.3 s | 36 tok/s | 410 tok/s |

Devstral is a dense model: all 24B parameters work on every token, against 12B active for
Super-VL, so one session alone is slower, but it keeps its speed better as sessions are added.
`client.py` also passed against it (key on every route, `run_shell` tool call).

`supervl-rtx` with MTP (`CODER_MTP=1`, 5 draft tokens, 45 s per level): it ran without the
crash seen on vLLM 0.28, with about 3 tokens accepted per step.

| Sessions | Requests | Errors | TTFT p50 | TTFT p95 | Speed per session | GPU total |
|---|---|---|---|---|---|---|
| 1 | 14 | 0 | 1.3 s | 2.2 s | 148 tok/s | 90 tok/s |
| 8 | 48 | 0 | 2.5 s | 7.0 s | 59 tok/s | 293 tok/s |
| 16 | 73 | 0 | 2.6 s | 6.9 s | 37 tok/s | 421 tok/s |

MTP makes a lone session 60% faster, but with 8 or more sessions the slowest first tokens pass
5 s and the total drops slightly: keep it off on a shared server, try it for one developer.

## 5. Stopping, monitoring, and controlling cost

```bash
modal app list                                   # app status (deployed / stopped, tasks)
modal container list                             # running containers (hence GPUs) = billed
modal app logs nemotron-coder-supervl-rtx        # last 100 lines
modal app logs -f nemotron-coder-supervl-rtx     # live follow
modal app stop nemotron-coder-supervl-rtx        # stops everything, the URL no longer answers
```

- **Billing**: only while a container is running. With `MIN_CONTAINERS = 0`, it shuts
  down by itself 5 min after the last request; `modal app stop` cuts it off immediately.
- **After a `stop`**: `modal deploy coder/serve.py` brings the app back into service (same URL).
- **The volumes** `huggingface-cache` and `vllm-cache` persist: the weights are downloaded
  only once. Storage cost is low; delete with `modal volume delete <name>` if needed.
- **Cap**: set a spending limit in the Modal workspace settings
  (Settings → Usage / Billing).
- **Where the money goes**: `modal billing summary` (or `--for "this month"`). Measured on
  2026-10-27 for this lab: ~$20 of deployed apps (the `serve.py` GPU, including the 7
  restarts caused by the MTP crash), $3.34 of ephemeral apps (reproduction tests),
  volume storage covered by the free storage allowance.
- **vLLM metrics** (tokens/s, cache): `$CODER_URL/metrics`, Prometheus format.

## 6. Connecting the coding agent

### 6.0 Hermes Desktop (Hermes Agent)

[Hermes Agent](https://github.com/NousResearch/hermes-agent) (Nous Research, MIT licence) is an
open-source agent with a desktop app, a CLI and a TUI that share one configuration. It has a
built-in `nvidia` provider for build.nvidia.com, accepts any OpenAI-compatible endpoint, and
NVIDIA publishes a [playbook](https://build.nvidia.com/playbooks/hermes-agent/overview) for
running it on Nemotron. [hermes/config.yaml](hermes/config.yaml) is a complete profile for this lab:

| Block | What it sets |
|---|---|
| `model` | The free build.nvidia.com API with Nemotron 3.5 Super-VL (key `NVIDIA_API_KEY`) |
| `providers.nemotron-modal` | Your Modal endpoint, `${CODER_URL}/v1` with the key `NEMOTRON_API_KEY`. Model listing is off, so opening the model picker never wakes the GPU |
| `providers.nemotron-onprem` | The server from `onprem/docker-compose.yml`, `http://localhost:8000/v1` |
| `model_aliases` | Short names: `super-vl`, `lightning`, `ultra` (free API), `modal-supervl` (default endpoint model), `modal-super`, `modal-devstral`, `modal-ultra`, `onprem-supervl`, `onprem-super`, `onprem-devstral`. A `modal-*` alias only works when `CODER_URL` points at the matching tier's app |
| `auxiliary.title_generation` | Session titles on Lightning; other side tasks use the main model |
| `mcp_servers` | The NVIDIA docs MCP servers; Dynamo, AIPerf and Guardrails are switched off while they answer 404 (section 7.1) |

Install it once, as its own profile, so your other Hermes settings, sessions and memory stay
as they are:

```bash
hermes profile create nvidia-lab
cp coder/hermes/config.yaml "$(hermes -p nvidia-lab config path)"
hermes -p nvidia-lab config migrate       # stamps the config for your Hermes version (answer N to new keys)
hermes -p nvidia-lab config env-path      # the profile's .env: add the lines from .env.example
hermes -p nvidia-lab -z "Reply exactly HERMES_OK"
```

Windows (PowerShell); the profile lives in `%LOCALAPPDATA%\hermes\profiles\nvidia-lab`:

```powershell
hermes profile create nvidia-lab
Copy-Item coder\hermes\config.yaml (hermes -p nvidia-lab config path)
hermes -p nvidia-lab config migrate
notepad (hermes -p nvidia-lab config env-path)
```

Keys never go in `config.yaml` or in the repo. They go in the profile's `.env`:
`NVIDIA_API_KEY` for the free API (Hermes Desktop can also store it under **Settings →
Providers**), `CODER_URL` and `NEMOTRON_API_KEY` for Modal, and `MODAL_KEY` / `MODAL_SECRET`
only with `CODER_PROXY_AUTH=1`. Variables exported in a terminal are not enough: the Hermes
gateway behind the desktop app reads `${CODER_URL}` and the keys from the profile's `.env`.

Usage:

1. Start Hermes Desktop and pick `nvidia-lab` in the profile rail at the foot of the sidebar;
   `hermes desktop --cwd /path/to/project` opens it on a project directory. If the app is also
   connected to a Hermes Cloud agent, first switch the gateway selector in the Sessions sidebar
   to this computer, or set **Settings → Gateways → Primary gateway → Connection mode** to
   Local: the profile lives on this computer, and opened on a cloud gateway it shows
   "Profile 'nvidia-lab' does not exist on this backend" and no models.
2. The default model is the free Super-VL. Switch with the composer's model picker or
   `/model <alias>`: `lightning` for quick answers, `modal-supervl` for your GPU endpoint (the
   first message after a pause waits 2 to 3 min while the GPU starts, then
   `modal app stop nemotron-coder-supervl-rtx` when you are done), `onprem-supervl` for your own
   server.
3. With `CODER_PROXY_AUTH=1`, uncomment `extra_headers` in the `nemotron-modal` block: Hermes
   then sends the Modal proxy token, so requests without it never start a GPU.
4. The CUDA MCP needs an NVIDIA Developer sign-in once, from a terminal (the desktop app
   cannot open it): `hermes -p nvidia-lab mcp login nvidia-cuda-docs`. Until then Hermes
   skips that server. `hermes -p nvidia-lab mcp list` shows which servers are on.
5. Project rules: Hermes reads `AGENTS.md` from the project. Copy `coder/AGENTS.md` into a
   project to give the agent its role of NVIDIA on-prem engineer.
6. If a vLLM endpoint returns tool calls as plain text and no tool runs, uncomment
   `streaming: false` under `model`: Hermes documents this fix for some vLLM tool-call and
   reasoning parser combinations.

### 6.1 OpenCode

This is the harness NVIDIA uses to measure Nemotron on SWE-bench.

```bash
npm i -g opencode-ai
cp coder/opencode.json coder/AGENTS.md /path/to/your/project/
cd /path/to/your/project
export CODER_URL=... NEMOTRON_API_KEY=...       # OpenCode reads {env:...} at startup
opencode
```

- `opencode.json` declares two providers: `nvidia-build` (free API, key `NVIDIA_API_KEY`), the
  default, with Lightning as `small_model` for titles and summaries; and `nemotron` (your Modal
  endpoint, needs `CODER_URL` and `NEMOTRON_API_KEY`). To switch models: `/models` in OpenCode.
  The free API is the default so a session never wakes a billed GPU by accident.
- For Ultra, select `Nemotron 3 Ultra (Modal)` **and** point `CODER_URL` at the URL of the
  `nemotron-coder-ultra-b200` app.
- The NVIDIA MCP servers are declared in the `mcp` section; the CUDA MCP asks for an
  NVIDIA Developer sign-in on the first call, and Dynamo, AIPerf and Guardrails are switched off
  (`"enabled": false`) while they answer 404 (section 7.1).
- `AGENTS.md` gives the agent its role as an NVIDIA on-prem engineer and forces it to check flags
  and versions in the MCP servers rather than from memory.

### 6.2 Other OpenAI-compatible clients

| Parameter | Value |
|---|---|
| Base URL | `$CODER_URL/v1` |
| Key | `$NEMOTRON_API_KEY` |
| Model | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` (or the Ultra id) |

Aider:

```bash
aider --openai-api-base $CODER_URL/v1 --openai-api-key $NEMOTRON_API_KEY \
      --model openai/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4
```

Continue / Cline / Roo: "OpenAI compatible" provider with the three values above.

Zed still works as an OpenAI-compatible client with these values, but it sends only the bearer
key, so deploy without `CODER_PROXY_AUTH` for it.

### 6.3 Claude Code

Claude Code speaks the Anthropic Messages API, not the OpenAI API: it needs a translation proxy
(LiteLLM) in front of vLLM. Possible, but Hermes and OpenCode are the direct paths.

## 7. NVIDIA MCP servers and skills

### 7.1 Public MCP servers (verified on 2026-10-24)

| Server | URL | Content |
|---|---|---|
| CUDA docs (official Nsight) | `https://api.copilot.nsight.ngc.nvidia.com/mcp/cuda-docs` | CUDA docs + samples. NVIDIA Developer account sign-in on the first call |
| Dynamo | `https://docs.nvidia.com/dynamo/_mcp/server` | Distributed serving, KV routing, disaggregated prefill/decode, recipes |
| AIPerf | `https://docs.nvidia.com/aiperf/_mcp/server` | LLM endpoint benchmarking |
| NeMo Guardrails | `https://docs.nvidia.com/nemo/guardrails/_mcp/server` | Guardrails |
| Brev | `https://docs.nvidia.com/brev/_mcp/server` | NVIDIA GPU cloud (disabled by default in `opencode.json`) |
| NemoClaw, Infra Controller | `https://docs.nvidia.com/{nemoclaw,infra-controller}/_mcp/server` | As needed |

**Status on 2026-12-08** (same as on 2026-11-17): the Dynamo, AIPerf and Guardrails servers
answer `404` to MCP requests, although NVIDIA's own pages (for example the Guardrails
[use with an AI agent](https://docs.nvidia.com/nemo/guardrails/latest/get-started/use-with-ai-agent)
page) still list these URLs; Brev answers normally and the CUDA server asks for a sign-in. The
Hermes and OpenCode configs keep the official URLs but switch those three off
(`enabled: false`); turn them back on when they answer again. Until then, use the `llms.txt`
route below, which answers for all four products.

- **Hermes**: `mcp_servers` in [hermes/config.yaml](hermes/config.yaml);
  `hermes -p nvidia-lab mcp list` shows which ones are on.
- **Claude Code**: `.mcp.json` at the repo root declares them; Claude Code offers to
  enable them when you open the project (it has no per-server off switch in that file, so the
  three servers above fail to connect until NVIDIA brings them back). Global install:
  `claude mcp add --scope user --transport http nvidia-cuda-docs https://api.copilot.nsight.ngc.nvidia.com/mcp/cuda-docs`
- **Without MCP**: all NVIDIA docs on Fern expose `/llms.txt` and a Markdown version
  of each page (append `.md` to the URL), for example https://docs.nvidia.com/dynamo/llms.txt.
- **On-prem / sensitive data**: self-hosted version of the CUDA MCP,
  [Nsight Copilot Blueprint](https://github.com/NVIDIA-AI-Blueprints/nsight-copilot)
  (Ubuntu 22.04+, Docker Compose v2, NVIDIA Container Toolkit, 200 GB of disk).

### 7.2 Official NVIDIA skills

Full catalog: `npx skills add nvidia/skills --list` (400+ skills). The most useful here:

| Skill | For |
|---|---|
| `dynamo-recipe-runner` | Deploying a Dynamo recipe (model × backend × GPU) on Kubernetes |
| `dynamo-router-starter` | Round-robin / KV-aware / least-loaded routing |
| `dynamo-interconnect-check` | Checking NIXL/UCX/NCCL over RDMA/NVLink after deployment |
| `dynamo-troubleshoot` | Diagnosing a broken Dynamo deployment |
| `nvshmem-select-remote-transport` | Choosing the NVSHMEM inter-node transport |
| `doca-gpunetio-ib-write-bw` | Measuring GPU-driven RDMA WRITE bandwidth |
| `compute-sanitizer-diagnose-cuda-bugs` | Memory bugs / races in a CUDA kernel |
| `tilegym-cutile-python` | Writing cuTile kernels |
| `rag-blueprint` | Deploying the NVIDIA RAG Blueprint |
| `nemotron-customize` | Fine-tuning / RL of Nemotron |

```bash
npx skills add nvidia/skills --skill dynamo-recipe-runner --agent claude-code --global --yes
```

Restart the agent after installation.

## 8. Multi-node InfiniBand / RDMA

Modal Clusters (GA since October 2026):

- `@modal.clustered(size=N, rdma=True)` under `@app.function` or `@app.server`.
- Up to 32 nodes / 256 GPUs per cluster; 3,200 Gbps of RDMA per node (6,400 on B300).
- Full nodes only: `H100:8` is valid, `H100:4` is not.
- All nodes start together or not at all; if one node fails, the whole cluster is
  stopped.
- Modal sets the NCCL variables by itself. `experimental_options={"efa_disabled": True}` forces an
  InfiniBand Verbs host if a tool does not support EFA (at the cost of wait times).
- The image must provide `libibverbs.so.1` and `libmlx5.so.1`: the scripts install
  `libibverbs1` and `ibverbs-providers`.

### 8.1 Validate the network (do this first)

```bash
modal run coder/ib_bench.py              # 2 × H100:8, ~$63/h, a few minutes (~$3-5)
modal run coder/ib_bench.py --gpu B200   # 2 × B200:8
```

What you should see:

| In the output | Meaning |
|---|---|
| `ibv_devinfo -l` lists `mlx5_*` devices | The InfiniBand/RoCE cards are visible |
| `nvidia-smi topo -m` | GPU ↔ NIC topology (NVLink `NV18`, `PIX/PXB` to the NICs) |
| `NET/IB` ... `GDRDMA` | InfiniBand with GPUDirect RDMA: the GPU writes directly to the network card |
| `NET/Socket` | TCP fallback: RDMA inactive, multi-node will be very slow |
| `busbw` at 1024 MiB | NCCL bus bandwidth in GB/s; 3,200 Gbps ≈ 400 GB/s raw per node |

The script also works on-prem: copy the `ALLREDUCE` block into `allreduce.py`, then, on
each node:

```bash
torchrun --nnodes 2 --node_rank <0|1> --nproc_per_node 8 \
         --master_addr <rank 0 ip> --master_port 29500 allreduce.py
```

### 8.2 Serving across several nodes (experimental)

```bash
modal run coder/serve_cluster.py::download_weights  # once, CPU only: ~1.1 TB into the volume
modal deploy coder/serve_cluster.py
CODER_URL=<printed url> python coder/client.py
modal app stop nemotron-coder-ultra-cluster        # ~$73/h: do not forget
```

- Ultra in BF16 (~1.1 TB) split as TP 8 within each node (NVLink) × PP 2 across nodes (RDMA).
- vLLM without Ray: rank 0 serves the API, rank 1 runs in `--headless` mode; Modal only sends
  HTTP traffic to rank 0.
- The weights are downloaded once by `download_weights`, before any GPU starts: both nodes share
  the volume, and two vLLM processes downloading the same files at once would race (vLLM's
  download lock only works inside one host). The nodes then start offline (`HF_HUB_OFFLINE=1`),
  and each start is a load-only start (`startup_timeout` 45 min).
- Untested so far: run it only after 3, 4 and 8.1 are validated. In the logs, look for
  `NET/IB/GDRDMA`.

## 9. Moving on-prem

### 9.1 A single server

Prerequisites: NVIDIA driver ≥ 575, Docker + NVIDIA Container Toolkit, a Blackwell GPU with ≥ 96 GB
(RTX PRO 6000, B200, DGX Spark). On Hopper, use the FP8 checkpoint with TP 4.

```bash
export HF_TOKEN=hf_xxx NEMOTRON_API_KEY=$(openssl rand -hex 32)
docker compose -f coder/onprem/docker-compose.yml up -d
docker compose -f coder/onprem/docker-compose.yml logs -f      # wait for "Application startup complete"
CODER_URL=http://localhost:8000 python coder/client.py
```

Offline (air-gapped):

1. On a connected machine: `docker pull vllm/vllm-openai:v0.28.0-ubuntu2404` then
   `docker save` (or push it to your local registry).
2. `hf download nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` then copy the cache.
3. On the server: `docker load`, restore the `hf-cache` volume, `HF_HUB_OFFLINE=1`.

### 9.2 Kubernetes cluster

1. **GPU Operator** (drivers, Container Toolkit, DCGM exporter).
2. **Network Operator** (OFED drivers, GPUDirect RDMA, InfiniBand / RoCE SR-IOV).
3. **KAI Scheduler** to start all the pods of a job together.
4. Validate the network with nccl-tests (`all_reduce_perf`): same `NET/IB/GDRDMA` criterion as in 8.1.
5. **Serve with KServe** (planned, not built in this lab yet): an `LLMInferenceService`
   (KServe 0.17 and newer, vLLM behind the llm-d scheduler) runs the same image, pinned
   revision and flags as `serve.py`, with `coder/auth.py` mounted and `HF_HUB_OFFLINE=1`.
   Rehearse the manifests on a small cluster before the GPU servers arrive.

### 9.3 Distributed serving with Dynamo

- NVIDIA Dynamo v1.6. Official Nemotron 3 Super recipe: 2 TP4 + EP workers on 8× B200,
  KV-aware routing, MTP; 1,388 tok/s/GPU measured under agentic load on B200.
- Next step: disaggregated prefill and decode, with the KV cache moving over NIXL on RDMA.
  This is where InfiniBand really pays off.
- Skills: `dynamo-recipe-runner` then `dynamo-interconnect-check`.
- Measure before/after each tuning change with AIPerf (TTFT, ITL, tok/s/GPU).

### 9.4 Sovereign setup: nothing leaves the site

For teams whose code must not reach a cloud service (defence and aerospace suppliers,
plant and OT software, regulated sectors, public bodies). The model, the agent, the docs and
the updates all stay inside the network.

1. **The model.** Serve one of the models in 9.5 with the compose file (9.1) or Kubernetes
   (9.2), from mirrored images and weights, `HF_HUB_OFFLINE=1`, pinned revision. Size it with
   the load test (4.4).
2. **Hermes points at it only.** In the profile, set `model.provider: custom:nemotron-onprem`
   and `model.default` to the served model, point `auxiliary.title_generation` at the same
   provider, and delete the `nvidia` aliases and the `mcp_servers` (cloud services).
3. **Hardening.** Uncomment the block at the end of
   [`hermes/config.yaml`](hermes/config.yaml):

   | Setting | Effect |
   |---|---|
   | `approvals.mode: manual` (or `smart`) and `approvals.deny` | Risky commands wait for a person; some never run |
   | `terminal.backend: docker`, `terminal.docker_network: false` | Agent commands run in a container with no network (`--network=none`), so an injected prompt cannot send code out |
   | `updates.check: false` | No update checks from the CLI |
   | `telemetry.shared_metrics.enabled: false`, `send: false` | The defaults, written out for the security review |

4. **NVIDIA docs.** The NVIDIA docs MCP servers are cloud services: switch them off and mirror
   the `https://docs.nvidia.com/<product>/llms.txt` pages the team needs on an internal web
   server.
5. **Updates.** Hermes Desktop updates itself at start-up, and `updates.check` does not cover
   it: pin the version, block its update host at the firewall, and update in a maintenance
   window. A self-update can keep the app unavailable for a few minutes.
6. **Central settings.** On Linux, Hermes' managed scope (`/etc/hermes`) pins settings for every
   user; on Windows, push the profile with your software deployment tool. For a shared web
   access, put the Hermes Webapp behind sign-in: a password on a trusted LAN or VPN, OIDC
   otherwise.
7. **Review.** Agent changes go through the normal Git review; the agent never pushes to
   protected branches. Map the controls to your security guidance (for France, ANSSI's
   recommendations on generative AI and the ANSSI/BSI paper on AI coding assistants).

### 9.5 Models you can download, and their licences

Checked on 2026-12-09 on each model card. Read the licence itself before a production use.

| Model | Licence | Fits on | Tier |
|---|---|---|---|
| [Nemotron 3.5 Super-VL 120B-A12B NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4) | [OpenMDW-1.1](https://openmdw.ai/license/1-1/) (permissive, commercial use allowed) | 1× RTX PRO 6000 (text only), H200, B200 | `supervl-rtx` |
| [Nemotron 3 Super 120B-A12B NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4) | [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/) | 1× RTX PRO 6000 | `super-rtx`, `super-b200` |
| [Nemotron 3 Ultra 550B-A55B NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4) | OpenMDW-1.1 | 4× B200 | `ultra-b200` |
| [Nemotron 3.5 Lightning 30B-A3B NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4) | OpenMDW-1.1 | one smaller GPU (see its card) | not in `serve.py`; a fast helper model |
| [Nemotron 3.5 Bolt 74B-A9B 24GB GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF) | OpenMDW-1.1 | one 24 GB GPU (llama.cpp) | not in `serve.py` |
| [Mistral Devstral Small 2 24B](https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512) | Apache 2.0 | 1× RTX PRO 6000; one 24 GB GPU with a shorter context, per its card | `devstral-rtx` |

OpenMDW-1.1 is a new licence from the Linux Foundation; it was under review by the Open Source
Initiative at the time of writing.

## 10. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `module 'client' has no attribute 'app'` | `client.py` run with `modal run` | `python coder/client.py` (section 4.1) |
| `We were unable to determine the version of Python installed in the Image` | vLLM 0.28 images are based on Ubuntu 24.04: `python3` exists, `python` does not | Already fixed: the image runs `ln -sf /usr/bin/python3 /usr/bin/python`. Keep this line if you change the image |
| `503 {"error":"no upstreams available"}` | No container is running (cold start or idle app) | Wait: the client retries by itself. Follow with `modal app logs -f ...` |
| 503 lasting more than 40 min | Startup failed | `modal app logs nemotron-coder-super-rtx`: look for `Error`, `CUDA out of memory`, Hugging Face `401` |
| `401 Unauthorized` on `/v1/*` | Key missing or different from the one in the secret | Check `echo $NEMOTRON_API_KEY`; if lost, recreate the secret (2.3) and redeploy |
| `Set CODER_URL and NEMOTRON_API_KEY first.` | Variables not exported in this terminal | `export ...` or `set -a; source .env; set +a` |
| `404` on the URL | `/v1` added twice, or wrong app | `CODER_URL` **without** `/v1`; check the URL in `modal app list` / the dashboard |
| `openai.APIError: EngineCore encountered an issue` mid-answer | The vLLM engine crashed on the GPU: logs show `CUDA error: unspecified launch failure` + `Xid 31 ... MMU Fault` (see 10.1) | The deployment runs with MTP: redeploy without it (`modal deploy coder/serve.py`, MTP off by default). The client retries twice, but with MTP every retry crashes again |
| `FAIL tool calling: no tool call` | Tool parser missing or different model | Keep `--enable-auto-tool-choice --tool-call-parser qwen3_coder` |
| Answer cut mid-sentence, `WARN answer cut at max_tokens=...` | Token budget reached | `--max-tokens 32768` (or more) |
| The container is still running after the answer | Normal: it stays warm for 5 min (`SCALEDOWN_WINDOW`) for the next question | Wait, or `modal app stop nemotron-coder-super-rtx` to cut it off right away |
| `CODER_TIER='x': choose one of ...` | Typo in the tier | `super-rtx`, `supervl-rtx`, `devstral-rtx`, `super-b200` or `ultra-b200` |
| `Secret 'huggingface-secret' not found` | Secret missing in this workspace | Section 2.3 |
| `AttributeError: module 'modal' has no attribute 'clustered'` | Modal < 1.6.2 | `pip install -U "modal>=1.6.2"` |
| The GPU stays on | `MIN_CONTAINERS = 1` or regular requests | `modal container list`, then `modal app stop ...` |
| Ultra: no GPU available | 4× B200 unavailable in the region | Retry later or remove `compute_region` in `serve.py` |
| `charmap codec can't encode` (Windows) | Windows console not in UTF-8 | `$env:PYTHONUTF8 = "1"` before the `modal` command |

Diagnostic commands:

```bash
modal profile current
modal secret list
modal volume ls huggingface-cache
modal app list
modal container list
modal app logs nemotron-coder-super-rtx
```

### 10.1 GPU crash "EngineCore encountered an issue" (analyzed on 2026-10-27)

Symptoms on `super-rtx` with MTP enabled:

1. The client prints `503`s (cold start), the tool-call test passes, then the
   streamed answer stops with `openai.APIError: EngineCore encountered an issue`. The
   client's retries crash again on each new container.
2. `modal app logs nemotron-coder-super-rtx --search Error` shows
   `torch.AcceleratorError: CUDA error: unspecified launch failure` in `EngineCore`.
3. The system logs (`modal app logs ... -s system`) show at the same moment
   `[gpu-health] Xid 31 ... MMU Fault ... FAULT_PDE ACCESS_TYPE_VIRT_WRITE`.

Diagnosis:

- **Xid 31** = a CUDA kernel wrote to an unmapped GPU memory address. 7 crashes on
  7 different physical GPUs: this is not a faulty card (a hardware failure tends to produce
  Xid 48/79/94 instead), it is a software bug in vLLM 0.28.
- The vLLM dump (`dump_input.py`) places every crash at the **first MTP speculative decoding
  step** (`scheduled_spec_decode_tokens: [-1, -1, -1]`), right after the prompt prefill.
- Reproduced on Modal with the exact code of `serve.py` + `client.py` (RTX PRO 6000, `us` region,
  driver 610.57.04):

  | Config | Result |
  |---|---|
  | MTP enabled (`CODER_MTP=1`) | crashes on the very first streamed answer |
  | MTP disabled (`CODER_MTP=0`) | 3/3 succeeded, TTFT 0.1 s, ~88 tokens/s |

- Requests sent another way (`requests` library, same apparent parameters) did not
  crash with MTP: the trigger also depends on the exact shape of the request.
  An agent like OpenCode sends its own requests, so you should not count on that.

What is in place:

- **MTP is off by default** in `serve.py`. Redeploying is enough:
  `modal deploy coder/serve.py`.
- `client.py` retries the answer up to 2 times if the engine dies anyway; in an output file,
  the break is marked `--- answer restarted ---`.
- To retest MTP with a newer vLLM image: change the image tag in `serve.py`
  (keep the `ln -sf /usr/bin/python3 /usr/bin/python` line), deploy with `CODER_MTP=1`,
  then run `python coder/client.py`.

Check whether it is still this problem:

```bash
modal app logs nemotron-coder-super-rtx --since 2h --search "unspecified launch failure"
modal app logs nemotron-coder-super-rtx --since 2h -s system --search Xid
modal app logs nemotron-coder-super-rtx --since 2h --search "speculative_config"   # MTP active?
```

## 11. Advanced directions

- **Images with Super-VL**: `supervl-rtx` is text only. Screenshots, diagrams and scanned
  documents need the vision encoder, hence a bigger GPU (H200, B200) to keep a long context.
- **MTP for one developer**: on `supervl-rtx`, `CODER_MTP=1` ran cleanly and gave one session
  148 tokens/s instead of 93, but slowed first tokens with 8 sessions or more (4.4). A
  single-user endpoint can turn it on.
- **More sessions per GPU**: raise `--max-num-seqs` above 16 on `supervl-rtx` and run the load
  test again; the KV cache had room for far more.
- **Specialize the model** for your on-prem stack: `nemotron-customize` skill (SFT/PEFT with
  NeMo AutoModel or Megatron-Bridge, then RL with NeMo RL / NeMo Gym), `-Base-BF16` checkpoint.
- **RAG over your internal docs**: NeMo Retriever + Nemotron 3.5 Embed/Rerank, exposed as an MCP
  server (`nemo-retriever-mcp`) so the agent can search your runbooks.
- **Guardrails**: NeMo Guardrails in front of the endpoint if other teams use it.

## Sources

- [Modal pricing](https://modal.com/pricing), [GPU](https://modal.com/docs/guide/gpu), [Multi-node clusters](https://modal.com/docs/guide/multi-node-clusters)
- [vLLM recipe for Nemotron 3 Super](https://recipes.vllm.ai/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16), [Nemotron 3 Ultra NVFP4 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4)
- [Nemotron 3 Super technical report](https://arxiv.org/abs/2604.12374)
- [Dynamo recipe for Nemotron 3 Super](https://docs.nvidia.com/dynamo/latest/recipes/nemotron-3-super)
- [vLLM multi-node](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html)
- [NVIDIA Nsight AI / CUDA MCP](https://developer.nvidia.com/nsight-ai), [NVIDIA skills](https://github.com/NVIDIA/skills)
- Checked on 2026-11-17: [vLLM recipe for Nemotron 3 Super NVFP4](https://recipes.vllm.ai/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4)
  (same flags as `serve.py` on RTX Pro 6000, vLLM v0.28.0), [vLLM security](https://docs.vllm.ai/en/latest/usage/security/)
  (the key covers `/v1/*` only), [`vllm serve` options](https://docs.vllm.ai/en/stable/cli/serve/) (`--middleware`,
  `--revision`, `--headless`), [vLLM parallelism and scaling](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/),
  [Modal servers](https://modal.com/docs/guide/servers) and [proxy auth tokens](https://modal.com/docs/guide/webhook-proxy-auth),
  [CVE-2026-48746](https://nvd.nist.gov/vuln/detail/cve-2026-48746) (vLLM auth bypass, fixed in 0.22.0: the v0.28.0 image used here is not affected)
- Checked on 2026-12-08 with Hermes Agent 0.23.6: [NVIDIA playbook for Hermes Agent](https://build.nvidia.com/playbooks/hermes-agent/overview),
  Hermes [providers](https://hermes-agent.nousresearch.com/docs/integrations/providers) (built-in `nvidia`
  provider, named custom providers with `key_env`, `extra_headers`, `discover_models`),
  [profiles](https://hermes-agent.nousresearch.com/docs/user-guide/profiles),
  [MCP](https://hermes-agent.nousresearch.com/docs/user-guide/features/mcp) (`enabled: false`, `auth: oauth`) and
  [desktop app](https://hermes-agent.nousresearch.com/docs/user-guide/desktop)
- Checked on 2026-12-09: [Nemotron 3.5 Super-VL NVFP4 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4)
  (vLLM v0.32.0, one RTX PRO 6000 supported, OpenMDW-1.1) and its
  [vLLM recipe](https://recipes.vllm.ai/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4?hardware=rtx_pro_6000)
  (vLLM >= 0.31, 16,384 tokens with images on one RTX PRO 6000; text-only commands with `--language-model-only`),
  [Devstral Small 2 model card](https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512) (Apache 2.0,
  256k context, `--tool-call-parser mistral`), [OpenMDW-1.1](https://openmdw.ai/license/1-1/),
  Hermes [configuration](https://hermes-agent.nousresearch.com/docs/user-guide/configuration) (`approvals`,
  `terminal.docker_network`, `telemetry.shared_metrics`) and [updating](https://hermes-agent.nousresearch.com/docs/getting-started/updating)
  (`updates.check` covers the CLI, not the Desktop updater), [KServe 0.18 release](https://kserve.github.io/website/blog/kserve-0.18-release),
  [ANSSI generative AI security recommendations](https://cyber.gouv.fr/en/publications/security-recommendations-generative-ai-system),
  [ANSSI/BSI, AI coding assistants](https://cyber.gouv.fr/en/publications/jointly-led-international-publications/ai-coding-assistants/)
