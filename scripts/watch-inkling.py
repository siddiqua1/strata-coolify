#!/usr/bin/env python3
"""Record memory pressure and request the named test server's graceful shutdown.

SIGTERM is a request, not proof of exit: during model initialization this build
may not retain an early stop signal. Verify container exit and follow up only
when idle. There is deliberately no SIGKILL fallback or mid-batch forced stop.
The monitor never touches another service, swaps, or host power settings.
"""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import time


def host_available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable unavailable')


def container_state(container_id):
    result = subprocess.run(['docker', 'inspect', '--format', '{{json .State}}', container_id],
                            check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--container', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--vram-path', type=Path, default=Path('/sys/class/drm/card1/device/mem_info_vram_used'))
    p.add_argument('--vram-cap-gib', type=float, default=18.5)
    p.add_argument('--min-host-free-gib', type=float, default=3)
    p.add_argument('--interval', type=float, default=2)
    p.add_argument('--until-ready', action='store_true',
                   help='guard startup and return once Docker health is healthy; rearm before inference tests')
    args = p.parse_args(argv)
    if args.interval <= 0 or args.vram_cap_gib <= 0 or args.min_host_free_gib <= 0:
        p.error('limits and interval must be positive')
    # Resolve the container once; never match broad process-name patterns.
    try:
        result = subprocess.run(['docker', 'inspect', '--format', '{{.Id}}', args.container],
                                check=True, capture_output=True, text=True)
        container_id = result.stdout.strip()
        if len(container_id) != 64 or any(c not in '0123456789abcdef' for c in container_id):
            raise ValueError('Unexpected Docker container ID')
    except (subprocess.CalledProcessError, OSError, ValueError):
        print('Container status unverified: unable to resolve the target container.', flush=True)
        return 3
    stopping = False

    def stop_monitor(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop_monitor)
    signal.signal(signal.SIGINT, stop_monitor)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    last_state_check = float('-inf')
    with args.output.open('a') as out:
        while not stopping:
            vram = int(args.vram_path.read_text().strip())
            available = host_available()
            breach = (vram > args.vram_cap_gib * 2**30 or
                      available < args.min_host_free_gib * 2**30)
            row = {'time': time.time(), 'vram_total_used_bytes': vram,
                   'host_available_bytes': available, 'breach': breach}
            out.write(json.dumps(row) + '\n')
            out.flush()
            if breach:
                try:
                    subprocess.run(['docker', 'kill', '--signal=SIGTERM', container_id], check=True,
                                   capture_output=True)
                except (subprocess.CalledProcessError, OSError):
                    print('Container status unverified: unable to send SIGTERM to the resolved target.', flush=True)
                    return 3
                print('Memory guard triggered; sent SIGTERM to the inference container.', flush=True)
                return 2
            now = time.monotonic()
            if now - last_state_check >= 2:
                last_state_check = now
                try:
                    state = container_state(container_id)
                except (subprocess.CalledProcessError, OSError, ValueError):
                    print('Container status unverified: unable to inspect the resolved target.', flush=True)
                    return 3
                if not state.get('Running'):
                    if args.until_ready:
                        print('Startup status unverified: container stopped before readiness.', flush=True)
                        return 3
                    print('Inference container stopped. Exit code:', state.get('ExitCode'), flush=True)
                    return 0 if state.get('ExitCode') == 0 else 3
                if args.until_ready and state.get('Health', {}).get('Status') == 'healthy':
                    print('Startup ready within current memory limits; rearm guard before inference tests.', flush=True)
                    return 0
            time.sleep(args.interval)
    if args.until_ready:
        print('Startup status unverified: monitor interrupted before readiness.', flush=True)
        return 3
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
