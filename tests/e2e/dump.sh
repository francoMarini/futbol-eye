#!/usr/bin/env bash
# Diagnostics of a failed e2e run. Aborts the workers to get their Python stacks into the logs.
set -uo pipefail

docker compose ps --all
docker compose top
for container in $(docker compose ps --quiet worker); do
  docker exec -i "$container" python - <<'PY'
import os
import signal
import time
from pathlib import Path

# Highest PID first: a job's process goes before its RQ parent, which would otherwise take it
# down. The pause keeps the two stacks apart in the log.
pids = sorted((int(p.name) for p in Path("/proc").glob("[0-9]*")), reverse=True)
for pid in pids:
    if pid in (1, os.getpid()):
        continue
    try:
        if b"python" in Path(f"/proc/{pid}/cmdline").read_bytes():
            print("aborting", pid, flush=True)
            os.kill(pid, signal.SIGABRT)
            time.sleep(2)
    except OSError:
        pass
PY
done
sleep 3
docker compose logs --no-color --timestamps
