"""Load test for a coder endpoint: how many agent sessions one GPU serves at once.

Each simulated session replays agent turns in a loop, the way Hermes or OpenCode talks to the
model: the same long prefix every turn (system prompt and tool descriptions, ~20k tokens by
default), the session's own history, then a new question, streamed back at a fixed length.
The prefix repeats, so the server's prefix cache counts, as it does with a real agent.

  export CODER_URL=https://<workspace>--nemotron-coder-supervl-rtx-server.us-west.modal.direct
  export NEMOTRON_API_KEY=...
  python coder/load_test.py                          # 1, 2, 4, 8 and 16 sessions, 60 s each
  python coder/load_test.py --levels 1 8 16 24 --duration 90 --json results.json

For each level it prints the requests completed, the errors, the time to first token (median
and 95th percentile), the generation speed one session sees, and the GPU's total output
tokens/s. It then names the largest level that met both targets (--max-ttft, --min-speed).

A session is an agent at work, not a developer: people read, think and type between turns, so
one busy session usually stands for more than one developer. Answers are forced to a fixed
length (vLLM's ignore_eos), so run it against vLLM, not build.nvidia.com.
Endpoint deployed with CODER_PROXY_AUTH=1: also export MODAL_KEY and MODAL_SECRET.
Standard library only.
"""

import argparse
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

MINUTES = 60  # seconds
CHARS_PER_TOKEN = 3.3  # code and English prose; the server's own count is printed per level

QUESTIONS = [
    "Write a Kubernetes manifest that runs this server on one GPU with a readiness probe on /health.",
    "Explain what --max-num-seqs changes for this server and when to raise it.",
    "Add a retry with exponential backoff to the HTTP call in client.py. Show the diff.",
    "Write a pytest test that checks /health stays open without a key while /metrics refuses.",
    "Which NCCL environment variables would you set for an InfiniBand cluster, and why?",
    "Review wait_ready in serve.py for race conditions and propose a fix.",
    "Write a bash script that prints the GPU driver, CUDA and container toolkit versions.",
    "Convert the docker compose service in onprem/ to a systemd unit with the same limits.",
]


def proxy_headers() -> dict[str, str]:
    """Modal proxy token headers, for an endpoint deployed with CODER_PROXY_AUTH=1."""
    key, secret = os.environ.get("MODAL_KEY"), os.environ.get("MODAL_SECRET")
    return {"Modal-Key": key, "Modal-Secret": secret} if key and secret else {}


def corpus() -> str:
    root = Path(__file__).resolve().parent
    files = sorted(root.glob("*.py")) + [root / "README.md"]
    return "\n\n".join(p.read_text(encoding="utf-8") for p in files)


def filler(text: str, n_tokens: int, salt: str) -> str:
    """About n_tokens of the lab's own code and docs; the salt makes each session's text unique."""
    n_chars = int(n_tokens * CHARS_PER_TOKEN)
    start = sum(map(ord, salt)) * 997 % len(text)
    rotated = text[start:] + "\n" + text[:start]
    body = (rotated * (n_chars // len(rotated) + 1))[:n_chars]
    return f"[{salt}]\n{body}"


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile; None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def request(base_url: str, key: str, path: str, body: dict | None = None, timeout: float = 60):
    headers = {"Authorization": f"Bearer {key}", **proxy_headers()}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    req = urllib.request.Request(base_url.rstrip("/") + path, data=data, headers=headers,
                                 method="POST" if body is not None else "GET")
    return urllib.request.urlopen(req, timeout=timeout)


def wait_ready(base_url: str, key: str, timeout: int = 40 * MINUTES) -> str:
    """Return the served model id; wait while the endpoint answers 502/503/504 (cold start)."""
    deadline = time.time() + timeout
    while True:
        try:
            with request(base_url, key, "/v1/models") as r:
                return json.load(r)["data"][0]["id"]
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                sys.exit(f"FAIL key refused (HTTP {e.code}): check NEMOTRON_API_KEY (and MODAL_KEY/MODAL_SECRET)")
            if e.code not in (502, 503, 504) or time.time() > deadline:
                raise
            status = e.code
        except (urllib.error.URLError, TimeoutError, OSError):
            if time.time() > deadline:
                raise
            status = "no connection"
        print(f"server starting ({status}), retrying in 15 s...", file=sys.stderr)
        time.sleep(15)


def one_turn(base_url: str, key: str, body: dict) -> dict:
    """Stream one answer; return its timings, or {"error": ...}."""
    start = time.perf_counter()
    first = None
    usage = None
    chunks = 0
    try:
        with request(base_url, key, "/v1/chat/completions", body, timeout=10 * MINUTES) as r:
            for raw in r:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                        first = first or time.perf_counter()
                        chunks += 1
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}"}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        return {"error": type(e).__name__}
    end = time.perf_counter()
    if first is None:
        return {"error": "no tokens"}
    # usage counts tokens; with speculative decoding one chunk can carry several
    completion = (usage or {}).get("completion_tokens") or chunks
    return {
        "ttft": first - start,
        "speed": (completion - 1) / max(end - first, 1e-6),
        "completion": completion,
        "prompt": (usage or {}).get("prompt_tokens"),
    }


def turn_body(model: str, prefix: str, history: str, turn: int, out_tokens: int, nemotron: bool) -> dict:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": prefix},
            {"role": "user", "content": "Here is the project I am working on:\n" + history},
            {"role": "assistant", "content": "I have read the project. What should I do next?"},
            {"role": "user", "content": QUESTIONS[turn % len(QUESTIONS)]},
        ],
        "max_tokens": out_tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,  # vLLM: every answer has the same length, so levels compare fairly
    }
    if nemotron:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return body


def run_level(base_url: str, key: str, model: str, sessions: int, duration: float, prefix: str,
              histories: list[str], out_tokens: int, nemotron: bool) -> dict:
    results: list[dict] = []
    lock = threading.Lock()
    deadline = time.perf_counter() + duration

    def session(i: int):
        turn = 0
        while time.perf_counter() < deadline:
            r = one_turn(base_url, key, turn_body(model, prefix, histories[i], turn, out_tokens, nemotron))
            with lock:
                results.append(r)
            turn += 1
            if "error" in r:
                time.sleep(2)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=session, args=(i,), daemon=True) for i in range(sessions)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0  # includes the answers that finish after the deadline

    ok = [r for r in results if "error" not in r]
    ttfts = [r["ttft"] for r in ok]
    prompts = [r["prompt"] for r in ok if r["prompt"]]
    return {
        "sessions": sessions,
        "requests": len(ok),
        "errors": len(results) - len(ok),
        "error_kinds": sorted({r["error"] for r in results if "error" in r}),
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "session_tok_s_p50": percentile([r["speed"] for r in ok], 50),
        "total_tok_s": sum(r["completion"] for r in ok) / wall,
        "prompt_tokens_mean": round(sum(prompts) / len(prompts)) if prompts else None,
    }


def fmt(value: float | None, unit: str, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}{unit}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 8, 16], help="concurrent sessions to test")
    p.add_argument("--duration", type=float, default=60, help="seconds per level (default 60)")
    p.add_argument("--prefix-tokens", type=int, default=20000, help="shared prefix per turn (default 20000)")
    p.add_argument("--history-tokens", type=int, default=2000, help="each session's own history (default 2000)")
    p.add_argument("--output-tokens", type=int, default=300, help="answer length (default 300)")
    p.add_argument("--max-ttft", type=float, default=5.0, help="target: 95th percentile TTFT in s (default 5)")
    p.add_argument("--min-speed", type=float, default=20.0, help="target: median tokens/s per session (default 20)")
    p.add_argument("--model", help="model id (default: the first one the server lists)")
    p.add_argument("--json", help="also write the results to this file")
    a = p.parse_args()

    base_url = os.environ.get("CODER_URL", "")
    key = os.environ.get("NEMOTRON_API_KEY")
    if not base_url or not key:
        sys.exit("Set CODER_URL and NEMOTRON_API_KEY first.")

    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    served = wait_ready(base_url, key)
    model = a.model or served
    nemotron = "nemotron" in model.lower()
    text = corpus()
    prefix = filler(text, a.prefix_tokens, "shared prefix")
    histories = [filler(text, a.history_tokens, f"session {i}") for i in range(max(a.levels))]
    print(f"model {model}; warming the prefix cache...", file=sys.stderr)
    warm = one_turn(base_url, key, turn_body(model, prefix, histories[0], 0, 16, nemotron))
    if "error" in warm:
        sys.exit(f"FAIL warmup request: {warm['error']}")

    header = f"{'sessions':>8} {'requests':>8} {'errors':>6} {'TTFT p50':>9} {'TTFT p95':>9} " \
             f"{'speed/session':>14} {'GPU total':>11} {'prompt':>7}"
    print(header)
    levels = []
    for n in a.levels:
        r = run_level(base_url, key, model, n, a.duration, prefix, histories, a.output_tokens, nemotron)
        levels.append(r)
        print(f"{n:>8} {r['requests']:>8} {r['errors']:>6} {fmt(r['ttft_p50_s'], ' s'):>9} "
              f"{fmt(r['ttft_p95_s'], ' s'):>9} {fmt(r['session_tok_s_p50'], ' tok/s', 0):>14} "
              f"{fmt(r['total_tok_s'], ' tok/s', 0):>11} {r['prompt_tokens_mean'] or '-':>7}", flush=True)
        if r["error_kinds"]:
            print(f"         errors: {', '.join(r['error_kinds'])}", file=sys.stderr)

    within = [r["sessions"] for r in levels
              if r["requests"] and not r["errors"]
              and r["ttft_p95_s"] <= a.max_ttft and r["session_tok_s_p50"] >= a.min_speed]
    targets = f"TTFT p95 <= {a.max_ttft:g} s, speed >= {a.min_speed:g} tok/s per session, no errors"
    if within:
        print(f"Largest level within targets ({targets}): {max(within)} concurrent sessions")
    else:
        print(f"No level met the targets ({targets})")

    if a.json:
        settings = {k: getattr(a, k) for k in ("levels", "duration", "prefix_tokens", "history_tokens",
                                               "output_tokens", "max_ttft", "min_speed")}
        out = {"model": model, "started": started, "settings": settings, "levels": levels}
        Path(a.json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
