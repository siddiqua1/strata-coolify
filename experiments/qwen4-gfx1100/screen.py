"""Screen an already running local recipe. Emit timings and digests only."""

import hashlib
import json
import os
import runpy
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
Client = runpy.run_path(str(ROOT / "scripts/qualify-qwen4-strata.py"))["Client"]
MODEL = "qwen4-35b-a3b"


def sample(client, prompt, limit, expected=None):
    response = client.chat_json(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": "low",
            "temperature": 0,
            "max_tokens": limit,
        }
    )
    message = response["message"]
    answer = (message.get("content") or "").strip()
    text = (message.get("reasoning_content") or "") + answer
    timing = response["document"]["timings"]
    count = timing["predicted_n"]
    if (
        count <= 0
        or count != response["usage"]["completion_tokens"]
        or timing["predicted_per_second"] <= 0
    ):
        raise ValueError("invalid decode accounting")
    if expected is None:
        if count != limit or len(set(text.split())) < 24:
            raise ValueError("short or repetitive generation")
    elif answer != expected or response["finish_reason"] != "stop":
        raise ValueError("code copy mismatch")
    return {
        "tokens": count,
        "reasoning": response["usage"].get("reasoning_tokens"),
        "visible": bool(answer),
        "decode": timing["predicted_per_second"],
        "prefill": timing["prompt_per_second"],
        "cached": timing["cache_n"],
        "proposed": timing["draft_n"],
        "accepted": timing["draft_n_accepted"],
        "sha256": hashlib.sha256(
            json.dumps(message, sort_keys=True).encode()
        ).hexdigest(),
    }


def screen(client):
    engine = client.metrics()["engine"]
    if (
        engine["model"] != "qwen4-35b-a3b-gsq-rco-q3_k_xxs"
        or engine["expert_slots"] != 10240
        or engine["max_context"] != 131072
        or engine["kv"] != "q4_0"
        or engine["drafting"] not in ("mtp", "dflash2")
        or len(client.slots()) != 1
    ):
        raise ValueError("expected the single-slot Qwen4 gfx1100 experiment")
    print(
        json.dumps(
            {
                key: engine[key]
                for key in (
                    "model",
                    "version",
                    "drafting",
                    "expert_slots",
                    "kv",
                    "max_context",
                    "lookup",
                )
            }
        ),
        flush=True,
    )
    for workload in ("generate", "copy"):
        rows = []
        for i in range(6):
            if workload == "generate":
                prompt = (
                    f"Worker 0, test {i}. Give a long numbered list of 60 distinct "
                    "and practical tips for learning Rust. Explain each in a sentence."
                )
                row = sample(client, prompt, 256)
            else:
                code = "\n".join(
                    f"const ITEM_{i}_{j}: usize = {i * 1000 + j};" for j in range(40)
                )
                row = sample(
                    client,
                    "Repeat every line below exactly. No code fences or explanation.\n"
                    + code,
                    1024,
                    code,
                )
            print(json.dumps({"workload": workload, "sample": i, **row}), flush=True)
            rows.append(row)
        if engine["gen"] != client.metrics()["engine"]["gen"]:
            raise ValueError("engine restarted")
        print(
            json.dumps(
                {
                    "workload": workload,
                    "median_decode": median(r["decode"] for r in rows),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    screen(Client("http://127.0.0.1:18080", os.environ["API_KEY"], 120))
