<p align="center">
  <img src="docs/assets/banner.svg" alt="NVIDIA Coding Agent Lab: Nemotron served with vLLM on Modal GPUs, wired into Hermes Agent and OpenCode, with NVIDIA docs MCP, an InfiniBand lab and an on-prem target" width="100%">
</p>

<p align="center">
  <a href="https://4math2379.github.io/nvidia-coding-agent-lab/"><img alt="Live demo: animated architecture" src="https://img.shields.io/badge/demo-animated%20architecture-0E1310?logo=githubpages&logoColor=white"></a>
  <a href="https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"><img alt="NVIDIA Nemotron 3" src="https://img.shields.io/badge/NVIDIA-Nemotron%203-76B900?logo=nvidia&logoColor=white"></a>
  <a href="https://docs.vllm.ai"><img alt="vLLM 0.28" src="https://img.shields.io/badge/vLLM-0.28-30A2FF"></a>
  <a href="https://modal.com"><img alt="Modal 1.6.2+" src="https://img.shields.io/badge/Modal-%E2%89%A51.6.2-62DE61"></a>
  <a href="https://www.python.org"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="coder/README.md#7-nvidia-mcp-servers-and-skills"><img alt="NVIDIA docs MCP" src="https://img.shields.io/badge/MCP-NVIDIA%20docs-8B5CF6?logo=modelcontextprotocol&logoColor=white"></a>
  <a href="coder/README.md#6-connecting-the-coding-agent"><img alt="Hermes Agent and OpenCode" src="https://img.shields.io/badge/agents-Hermes%20%C2%B7%20OpenCode-084CCF"></a>
  <a href="coder/README.md#4-testing-the-endpoint"><img alt="Smoke test passed on 2026-11-17" src="https://img.shields.io/badge/smoke%20test-passed%202026--11--17-2E9E3E"></a>
</p>

A hands-on lab for running an **NVIDIA-specialised coding agent**: Nemotron models served
with vLLM on [Modal](https://modal.com) serverless GPUs, wired into the
[Hermes Agent](https://github.com/NousResearch/hermes-agent) desktop app and
[OpenCode](https://opencode.ai), with NVIDIA's own docs
available to the agent through MCP servers. Everything is built to move from a cloud lab to
GPUs you own: the same container and flags run on-prem, and a multi-node InfiniBand lab
rehearses the cluster setup.

**[Open the animated architecture](https://4math2379.github.io/nvidia-coding-agent-lab/)**: every request, weight download, secret and RDMA flow, step by step.

[![Animated architecture of the lab](docs/preview.png)](https://4math2379.github.io/nvidia-coding-agent-lab/)

## What is inside

| Path | What it does |
|---|---|
| [`coder/serve.py`](coder/serve.py) | OpenAI-compatible vLLM endpoint on Modal. Five tiers: Nemotron 3 Super, Nemotron 3.5 Super-VL or Mistral Devstral Small 2 on 1× RTX PRO 6000 (~$3/h), Super on 1× B200, or Nemotron 3 Ultra on 4× B200. Scales to zero. |
| [`coder/auth.py`](coder/auth.py) | vLLM middleware: the bearer key on every route, not only `/v1/*` (used on Modal and on-prem). |
| [`coder/client.py`](coder/client.py) | Smoke test for any OpenAI-compatible endpoint: health, tool calling, streamed answer, throughput, automatic retry. |
| [`coder/load_test.py`](coder/load_test.py) | Load test: how many agent sessions one GPU serves at once, with agent-sized prompts. |
| [`coder/ib_bench.py`](coder/ib_bench.py) | NCCL all-reduce across 2 × 8 GPUs with RDMA on Modal Clusters, to prove InfiniBand (`NET/IB` + `GDRDMA`) before serving. |
| [`coder/serve_cluster.py`](coder/serve_cluster.py) | Experimental: Nemotron 3 Ultra BF16 across two 8× H200 nodes (tensor parallel inside a node, pipeline parallel over RDMA). |
| [`coder/hermes/config.yaml`](coder/hermes/config.yaml) | A Hermes Agent profile (desktop app, CLI): the free NVIDIA API by default, your Modal or on-prem endpoint one `/model` away, and the NVIDIA docs MCP servers. |
| [`coder/opencode.json`](coder/opencode.json), [`coder/AGENTS.md`](coder/AGENTS.md) | OpenCode setup and the agent's role: an engineer for NVIDIA hardware on-prem. |
| [`coder/onprem/docker-compose.yml`](coder/onprem/docker-compose.yml) | The same vLLM server on your own Blackwell GPU, air-gap ready. |
| [`.mcp.json`](.mcp.json) | NVIDIA docs MCP servers for Claude Code. |
| [`docs/`](docs/index.html) | The animated architecture page (GitHub Pages). |

The full deployment guide, with costs, cold-start timings and a troubleshooting table, is in
**[coder/README.md](coder/README.md)**.

## Quick start

1. **Free path, no GPU.** Get an API key at [build.nvidia.com](https://build.nvidia.com),
   then point any OpenAI-compatible client at `https://integrate.api.nvidia.com/v1`.
   Tested with tool calls on 2026-10-27:

   | Model | First token | Speed |
   |---|---|---|
   | `nvidia/nemotron-3.5-super-vl-120b-a12b` | 0.4 s | 64 tok/s |
   | `nvidia/nemotron-3.5-lightning-30b-a3b` | 0.2 s | 98 tok/s |

2. **Your own endpoint on Modal.**

   ```bash
   pip install -r requirements.txt
   modal setup
   modal secret create huggingface-secret HF_TOKEN=hf_xxx
   export NEMOTRON_API_KEY=$(openssl rand -hex 32)   # keep it: Modal cannot show it again
   modal secret create nemotron-api-key NEMOTRON_API_KEY=$NEMOTRON_API_KEY
   modal deploy coder/serve.py
   CODER_URL=<printed url> python coder/client.py
   ```

3. **In your coding agent.** Create a Hermes profile from
   [`coder/hermes/config.yaml`](coder/hermes/config.yaml) and open the project in Hermes
   Desktop, or copy `coder/opencode.json` and `coder/AGENTS.md` into a project for OpenCode.
   Section 6 of the guide covers both.

   ```bash
   hermes profile create nvidia-lab
   cp coder/hermes/config.yaml "$(hermes -p nvidia-lab config path)"
   hermes -p nvidia-lab config migrate         # stamps the config for your Hermes version
   # put NVIDIA_API_KEY (and, for Modal, CODER_URL + NEMOTRON_API_KEY) in the profile's .env:
   hermes -p nvidia-lab config env-path
   hermes -p nvidia-lab -z "Reply exactly HERMES_OK"   # one-shot check on the free API
   ```

## Lessons from running it

- **MTP speculative decoding is off by default.** With vLLM 0.28 on an RTX PRO 6000 it
  crashed the engine at the first speculative step (`CUDA error: unspecified launch failure`,
  GPU Xid 31). It reproduced on 7 different GPUs, and the same requests pass without it at
  ~88 tok/s. `CODER_MTP=1` turns it back on for newer vLLM images.
- **vLLM 0.28 images are Ubuntu 24.04** and ship `python3` only; Modal needs a `python`
  link to detect the interpreter (`serve.py` adds it).
- **Idle GPUs cost more than busy ones.** The container stops 5 minutes after the last
  request; keep Modal for lab work and the free API for daily coding.

## Security model

- A bearer key on **every** route except `/health`: vLLM alone only checks `/v1/*`, so
  [`coder/auth.py`](coder/auth.py) is loaded as vLLM middleware (Modal and on-prem). The key comes
  from a Modal Secret and never appears on a command line or in logs.
- Any request that reaches the Modal URL still starts the GPU before the key is checked:
  keep the URL private, or deploy with `CODER_PROXY_AUTH=1` so Modal's proxy refuses requests
  without a proxy token.
- Model revisions are pinned: `--trust-remote-code` only runs the reviewed commit.
- No keys in the repo or in the agent config: `.env` is git-ignored, and Hermes reads its keys
  from its own profile `.env`, outside the repo.
- One container at most (`max_containers=1`), which also caps the bill.
- On-prem: mirrored images and weights, `HF_HUB_OFFLINE=1`, no outbound calls at runtime.

## Sovereign use

The same stack runs where code must never leave the site: the model on your own GPUs (or a
national sovereign cloud), Hermes pointed at that endpoint only, agent commands in a container
with no network, no telemetry, updates pinned and brought in by hand. Section 9.4 of the guide
is the checklist; [`coder/hermes/config.yaml`](coder/hermes/config.yaml) ends with the matching
hardening block.

Models you can download and run offline (licences checked on 2026-12-09):

| Model | Licence | One RTX PRO 6000? |
|---|---|---|
| Nemotron 3.5 Super-VL 120B-A12B (NVFP4) | [OpenMDW-1.1](https://openmdw.ai/license/1-1/), permissive | Yes, text only (`supervl-rtx`) |
| Nemotron 3.5 Lightning 30B-A3B, Bolt 74B-A9B (24 GB GGUF) | OpenMDW-1.1 | Yes |
| Nemotron 3 Super 120B-A12B (NVFP4) | [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/) | Yes (`super-rtx`) |
| Nemotron 3 Ultra 550B-A55B (NVFP4) | OpenMDW-1.1 | No: 4× B200 |
| Mistral Devstral Small 2 24B | Apache 2.0 | Yes (`devstral-rtx`) |

## Status

The single-GPU endpoint, the client, the OpenCode setup and the free API path were tested end
to end. The Hermes profile was tested on 2026-12-08 with Hermes Agent 0.23.6: on the free API,
Super-VL and Lightning answer and Super-VL runs a terminal tool call; on the Modal Super
endpoint (one RTX PRO 6000), `/model modal-super` answers and runs a terminal tool call, at
about 3 s per request; against a local stand-in for the endpoint, the Modal proxy headers also
reach the server. On 2026-12-09, Nemotron 3.5 Super-VL (`supervl-rtx`, now the default) passed
the smoke test and the load test on one RTX PRO 6000: 16 agent sessions at once with
~21,700-token prompts, median time to first token 1.7 s, 35 tokens/s per session, no errors.
Mistral Devstral Small 2 (`devstral-rtx`) passed the same tests: 16 sessions, 1.8 s, 36 tokens/s
per session (guide, section 4.4). `ib_bench.py` and `serve_cluster.py` are written against Modal's
multi-node API but have not been run yet.

NVIDIA, Nemotron, Modal, vLLM, Hugging Face, Hermes Agent and Nous Research names and logos
belong to their owners; they are used here only to identify the technologies.

## License

[MIT](LICENSE). The models are not part of this repository: each keeps its own licence (see the
table in [Sovereign use](#sovereign-use)).
