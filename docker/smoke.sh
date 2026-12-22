#!/usr/bin/env bash
# Smoke test of a built image: docker/smoke.sh IMAGE
set -euo pipefail

image=$1

docker run --rm "$image" futbol-eye --help

# The heavy stack loads as the non-root user: CPU torch, matching torchvision ops, one OpenCV.
docker run --rm -i "$image" python - <<'PY'
import os
import tempfile
from importlib.metadata import PackageNotFoundError, distribution

import cv2
import torch
import torchvision
import trackers
import transformers
import ultralytics
import umap

assert os.getuid() == 1000, os.getuid()
assert torch.version.cuda is None, torch.version.cuda
boxes = torch.tensor([[0.0, 0.0, 9.0, 9.0], [0.0, 0.0, 9.0, 9.0]])
assert torchvision.ops.nms(boxes, torch.tensor([0.9, 0.8]), 0.5).tolist() == [0]
try:
    distribution("opencv-python")
except PackageNotFoundError:
    pass
else:
    raise SystemExit("opencv-python is installed next to opencv-python-headless")
for path in ("/data", "/models", os.environ["YOLO_CONFIG_DIR"]):
    tempfile.TemporaryFile(dir=path).close()
print("torch", torch.__version__, "torchvision", torchvision.__version__, "cv2", cv2.__version__)
PY

docker run --rm "$image" ffmpeg -hide_banner -version

# The default command serves the API and turns healthy without Redis, then stops on SIGTERM.
container=$(docker run --detach "$image")
trap 'docker rm --force "$container" >/dev/null' EXIT
status=starting
for _ in $(seq 60); do
  status=$(docker inspect --format '{{.State.Health.Status}}' "$container")
  [[ $status == starting ]] || break
  sleep 1
done
if [[ $status != healthy ]]; then
  echo "API container is $status" >&2
  docker logs "$container" >&2
  exit 1
fi
docker stop -t 20 "$container" >/dev/null
code=$(docker inspect --format '{{.State.ExitCode}}' "$container")
if [[ $code == 137 ]]; then
  echo "API container ignored SIGTERM and was killed" >&2
  exit 1
fi
