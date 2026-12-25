"""Run the local candidate inside the fork watchdog and record HTTP evidence."""

import argparse
import json
import os
import runpy
import secrets
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

HERE = Path(__file__).resolve()
RECIPE = HERE.parents[1] / "recipes/archlinux/qwen4-rdna3"
FORK = HERE.parents[2] / "strata-rdna3"
q = SimpleNamespace(**runpy.run_path(str(HERE.with_name("qualify-qwen4-strata.py"))))
MODEL = "qwen4-35b-a3b"
URL = "http://127.0.0.1:18080"
TIMEOUT = 3600


class ThreeDecoders(q.DecoderWindow):
    slot_count = 3


def require(condition, label):
    if not condition:
        raise q.QualificationError(label)


def payload(messages, tokens):
    return q._chat_payload(MODEL, messages, tokens, "off", False)


def smoke(client):
    anonymous = q.Client(URL, None, 10)
    try:
        with anonymous._open_raw(anonymous.models_url):
            raise q.QualificationError("anonymous model listing succeeded")
    except HTTPError as exc:
        exc.close()
        require(exc.code == 401, "missing 401")
    client.model_info(MODEL)
    reply = client.chat_json(
        payload([{"role": "user", "content": "Reply with only OK"}], 32)
    )
    require(reply["message"]["content"].strip() == "OK", "unexpected smoke reply")
    return {"anonymous": 401, "alias": MODEL, "chat": "OK"}


def document(client, target, index):
    codes = [secrets.token_hex(6) for _ in range(3)]
    line = f"Archive {index} entry with no special designation.\n"

    def render(n):
        if target == 250000:
            parts = [n // 60, n // 2, n - n // 60]
            text = ""
            previous = 0
            for position, code in zip(parts, codes):
                text += line * (position - previous) + f"Special archive code: {code}\n"
                previous = position
            return (
                text + line * (n - previous) + "List all three special archive codes."
            )
        return line * n + "Write a long numbered list of 500 distinct programming tips."

    def count(n):
        return q._dsh_count_tokens(client, MODEL, render(n), TIMEOUT)

    base = count(0)
    n, _ = q._dsh_calibrate_lines(
        count, base, (count(100) - base) / 100, target - 16, target + 16
    )
    return [{"role": "user", "content": render(n)}], codes


def concurrent(client, target):
    docs = [document(client, target, i) for i in range(3)]
    window = ThreeDecoders()
    with ThreadPoolExecutor(3) as pool:
        jobs = [
            pool.submit(client.chat_json, payload(messages, 512))
            for messages, _ in docs
        ]
        while target != 250000 and not any(job.done() for job in jobs):
            slots = client.metrics(timeout=30)["live"]["slots"]
            window.observe(time.monotonic(), slots)
            time.sleep(0.1)
        replies = [job.result() for job in jobs]
    lengths = [r["usage"]["prompt_tokens"] for r in replies]
    require(all(abs(n - target) <= 64 for n in lengths), "wrong actual prompt lengths")
    if target == 250000:
        hits = [
            sum(code in r["message"]["content"] for code in codes)
            for (_, codes), r in zip(docs, replies)
        ]
        follow = docs[0][0] + [
            replies[0]["message"],
            {"role": "user", "content": "Reply with only OK"},
        ]
        answer = client.chat_json(payload(follow, 32))
        require(answer["message"]["content"].strip() == "OK", "near-full follow-up")
        require(
            answer["usage"]["prompt_tokens"] >= lengths[0], "follow-up lost history"
        )
        require(hits == [3, 3, 3], "needle retrieval")
        return {"prompt_tokens": lengths, "hits": hits, "follow_up": "OK"}
    rate = window.report()
    require(rate["valid_rate"], rate["unavailable_reason"])
    return {
        "prompt_tokens": lengths,
        "decode": rate,
        "window_ns": [
            int(rate[k] * 1e9) for k in ("first_timestamp", "last_timestamp")
        ],
        "per_slot_tps": [
            n / rate["span_seconds"] for n in rate["per_slot_token_deltas"].values()
        ],
    }


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def locked(short):
    result = Path(os.environ["BENCH_RESULT"])
    require(
        result == Path(f"hip-build/run-{os.getppid()}.json"), "run under gpu-lock.py"
    )
    # A live server can be outside the benchmark lock. Never stop it or share its card.
    used = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text())
    require(used < 1 << 30, "GPU already occupied")
    client = q.Client(URL, q.load_api_key(), TIMEOUT)
    cid = docker(
        "compose",
        "-f",
        str(RECIPE / "compose.yaml"),
        "run",
        "--no-deps",
        "--service-ports",
        "--detach",
        "--rm",
        "inkling",
    )
    try:
        for _ in range(450):
            status = docker(
                "inspect", "-f", "{{.State.Status}} {{.State.Health.Status}}", cid
            )
            if status == "running healthy":
                break
            require(status == "running starting", f"startup failed ({status})")
            time.sleep(2)
        else:
            raise q.QualificationError("readiness timed out")
        report = {"image": docker("inspect", "-f", "{{.Image}}", cid), "samples": []}
        require(client.metrics()["engine"]["gen"] == 1, "engine restarted during load")
        report["smoke"] = smoke(client)
        if not short:
            for mode in ("off", "low"):
                args = SimpleNamespace(
                    model=MODEL, thinking=mode, smoke_tokens=1024, timeout=120
                )
                checks = q.run_smoke(client, args, MODEL)
                require(all(checks["gates"].values()), f"{mode} smoke failed")
                require(
                    checks["reasoning_observed"] == (mode == "low"), "reasoning mode"
                )
                report[mode] = checks["gates"]
            report["samples"] = [concurrent(client, n) for n in (65536, 176128)]
            report["retrieval"] = concurrent(client, 250000)
        require(client.metrics()["engine"]["gen"] == 1, "engine restarted")
        require(
            docker("inspect", "-f", "{{.RestartCount}}", cid) == "0",
            "container restarted",
        )
        report["restarts"] = 0
        report["container_pids"] = [
            int(pid) for pid in docker("top", cid, "-eo", "pid").split()[1:]
        ]
        result.write_text(json.dumps(report))
    finally:
        subprocess.run(
            ["docker", "rm", "-f", cid], check=True, stdout=subprocess.DEVNULL
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if "BENCH_RESULT" in os.environ:
        locked(args.smoke)
        return
    require(q.load_api_key(), "API_KEY required")
    cmd = [
        sys.executable,
        "rdna3/gpu-lock.py",
        sys.executable,
        str(HERE),
        *sys.argv[1:],
    ]
    output = subprocess.check_output(cmd, cwd=FORK, text=True)
    stats = json.loads(output.splitlines()[-1])
    save_report(stats, args.smoke)


def save_report(stats, short):
    require(not stats["interrupted"], "watchdog interrupted")
    report = {k: stats[k] for k in ("image", "smoke", "restarts", "samples")}
    report["captured_at_utc"] = q.utc_now()
    report["status"] = "smoke_only" if short else "passed"
    if not short:
        for key in ("off", "low", "retrieval"):
            report[key] = stats[key]
        for sample in report["samples"]:
            # Docker runs the engine outside the watchdog child's process group.
            observed = sample.pop("contention")
            require(observed["samples"] > 0, "no contention observations")
            foreign = any(
                pid not in stats["container_pids"] for pid, _ in observed["clients"]
            )
            sample["tag"] = "contended" if foreign else "clean"
    path = RECIPE / "qualification.json"
    if not short or not path.exists():
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
