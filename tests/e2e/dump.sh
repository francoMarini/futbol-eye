#!/usr/bin/env bash
# Diagnostics of a failed e2e run. Aborts the workers to get their Python stacks into the logs.
set -uo pipefail

docker compose ps --all
docker compose top
for container in $(docker compose ps --quiet worker); do
  docker exec -i "$container" python - <<'PY'
import os
import signal
from pathlib import Path

for proc in Path("/proc").glob("[0-9]*"):
    pid = int(proc.name)
    if pid in (1, os.getpid()):
        continue
    try:
        if b"python" in (proc / "cmdline").read_bytes():
            os.kill(pid, signal.SIGABRT)
    except OSError:
        pass
PY
done
sleep 3
docker compose logs --no-color --timestamps
