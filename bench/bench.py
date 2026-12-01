#!/usr/bin/env python3
"""Mesure le débit d'un endpoint OpenAI-compatible (llama-server).

Envoie --requests requêtes avec --concurrency clients simultanés et affiche :
  - le débit agrégé  = somme des completion_tokens / durée totale ;
  - le débit par flux = completion_tokens / latence de chaque requête
    (et timings.predicted_per_second de llama-server s'il est présent).

Bibliothèque standard uniquement.

  python3 bench.py --url https://<route>/v1/chat/completions --concurrency 4 --requests 16
"""

from __future__ import annotations

import argparse
import json
import ssl
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

PROMPT = (
    "Explique en détail, en au moins 300 mots, comment fonctionne un load balancer "
    "dans Kubernetes, puis donne un exemple de configuration."
)


@dataclass
class Result:
    ok: bool
    completion_tokens: int = 0
    latency_s: float = 0.0
    decode_tps: float | None = None
    error: str = ""


def one_request(
    url: str,
    model: str,
    max_tokens: int,
    timeout: float,
    api_key: str | None,
    ctx: ssl.SSLContext | None,
) -> Result:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": max_tokens,
            "temperature": 1.0,
            "stream": False,
        }
    ).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            data = json.load(resp)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return Result(ok=False, latency_s=time.perf_counter() - start, error=str(exc))
    latency = time.perf_counter() - start
    tokens = int((data.get("usage") or {}).get("completion_tokens") or 0)
    timings = data.get("timings") or {}
    decode = timings.get("predicted_per_second")
    return Result(
        ok=True,
        completion_tokens=tokens,
        latency_s=latency,
        decode_tps=float(decode) if decode is not None else None,
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="URL complète de /v1/chat/completions")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--requests", type=int, default=16)
    p.add_argument("--model", default="default")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--api-key", default=None, help="si llama-server tourne avec --api-key")
    p.add_argument("--insecure", action="store_true", help="ne pas vérifier le certificat TLS")
    args = p.parse_args()

    if args.concurrency < 1 or args.requests < 1:
        p.error("--concurrency et --requests doivent être >= 1")

    ctx = None
    if args.insecure:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

    results: list[Result] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(one_request, args.url, args.model, args.max_tokens, args.timeout, args.api_key, ctx)
            for _ in range(args.requests)
        ]
        for fut in as_completed(futures):
            r = fut.result()
            results.append(r)
            mark = "ok " if r.ok else "ERR"
            print(f"[{mark}] {r.completion_tokens:5d} tokens en {r.latency_s:6.1f} s {r.error}", flush=True)
    wall = time.perf_counter() - t0

    ok = [r for r in results if r.ok]
    total_tokens = sum(r.completion_tokens for r in ok)
    print()
    print(f"requêtes        : {len(ok)}/{len(results)} réussies, concurrence {args.concurrency}")
    print(f"durée totale    : {wall:.1f} s")
    print(f"tokens générés  : {total_tokens}")
    if wall > 0:
        print(f"débit agrégé    : {total_tokens / wall:.2f} tok/s")
    per_stream = [r.completion_tokens / r.latency_s for r in ok if r.latency_s > 0 and r.completion_tokens]
    if per_stream:
        print(f"par flux (e2e)  : médiane {statistics.median(per_stream):.2f} tok/s (inclut le prefill)")
    decode = [r.decode_tps for r in ok if r.decode_tps]
    if decode:
        print(f"par flux (décodage serveur) : médiane {statistics.median(decode):.2f} tok/s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
