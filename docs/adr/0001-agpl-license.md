# 0001. License the code and weights under AGPL-3.0-only

## Status

Accepted

## Context

FutbolEye uses Ultralytics YOLO26 for detection and keypoint models. Ultralytics is
licensed under AGPL-3.0 and states that models trained with it are also covered by
AGPL-3.0. A permissive licence for our code or weights would therefore conflict with the
upstream terms. Ultralytics also sells an enterprise licence, which this project does not
use (zero-cost constraint).

## Decision

The source code and the published model weights are licensed under AGPL-3.0-only. The
full licence text is in `LICENSE`, and `pyproject.toml` declares `AGPL-3.0-only`.

## Consequences

- Anyone who runs a modified version as a network service must offer its source code to
  the users of that service.
- Downstream users who want a proprietary licence must obtain an Ultralytics enterprise
  licence and replace the detection stack themselves.
- Model cards and the README state the licence of the weights explicitly.
- Dependencies must be compatible with AGPL-3.0 (Apache-2.0, MIT and BSD are).
