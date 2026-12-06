"""Measure the model API's output speed: one request per key (MODEL_TOKEN, MODEL_TOKEN2, MODEL_TOKEN3), nothing else
running. Normal is about 80-100 tokens/s; below about 50, big tasks hit the time cap and practice runs are noisy.
Keys come from the environment and are never printed.

  MSYS_NO_PATHCONV=1 docker run --rm --env-file <competition repo>/.env -v "$(pwd -W):/w" \
    --entrypoint python t1-smol:dev /w/tools/speed_probe.py
"""
import os
import time

from openai import OpenAI


def main() -> None:
    base = os.environ["MODEL_ENDPOINT"].rstrip("/") + "/v1"
    for i, var in enumerate(("MODEL_TOKEN", "MODEL_TOKEN2", "MODEL_TOKEN3")):
        if not os.environ.get(var):
            continue
        client = OpenAI(base_url=base, api_key=os.environ[var], max_retries=1, timeout=300)
        start = time.monotonic()
        reply = client.chat.completions.create(
            model=os.environ["MODEL_NAME"], max_tokens=1500,
            messages=[{"role": "user", "content": "Write a 900-word explanation of how a Black-Scholes delta hedge "
                                                  "works, in plain prose."}])
        took = time.monotonic() - start
        n = reply.usage.completion_tokens
        print(f"key {i + 1}: {n} tokens in {took:.1f} s = {n / took:.0f} tokens/s")


if __name__ == "__main__":
    main()
